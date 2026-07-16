"""Regression checks across data preparation, training, calibration and export."""

import csv
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import yaml
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from scripts.export_model import main as export
from scripts.prepare_data import (
    Sample,
    collect_folder_samples,
    collect_ham10000_samples,
    materialize_dataset,
    parse_split,
    stratified_split,
)
from scripts.train import training_weights
from src.data.loader import create_data_loaders
from src.evaluation.calibration import fit_temperature
from src.evaluation.metrics import MetricsCalculator
from src.models.runtime import build_model, load_checkpoint
from src.training.optimizer import get_optimizer
from src.training.scheduler import get_scheduler
from src.training.trainer import Trainer


RATIOS = parse_split(["train:7", "val:1.5", "test:1.5"])


def test_ham_split_reproducible_disjoint_and_auditable(tmp_path):
    meta = tmp_path / "HAM10000_metadata.csv"
    with meta.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "dx", "lesion_id"])
        for label in ("mel", "nv"):
            for i in range(20):
                name = f"{label}_{i}"
                Image.new("RGB", (20, 20), "white").save(tmp_path / f"{name}.jpg")
                writer.writerow([name, label, f"{label}_{i // 2}"])
    samples, names = collect_ham10000_samples(tmp_path, None, None)
    splits = stratified_split(samples, RATIOS, 0)
    assert splits == stratified_split(list(reversed(samples)), RATIOS, 0)
    assert splits != stratified_split(samples, RATIOS, 1)
    assert sum(map(len, splits.values())) == 40
    seen = {}
    for split, rows in splits.items():
        assert {row.label for row in rows} == {"melanoma", "melanocytic_nevus"}
        for row in rows:
            assert seen.setdefault(row.group_id, split) == split

    out = tmp_path / "prepared"
    materialize_dataset(splits, out, names, "copy", False)
    _, validation, _ = create_data_loaders(
        str(out),
        class_names=names,
        num_workers=0,
        mean=[1, 1, 1],
        std=[1, 1, 1],
    )
    assert next(iter(validation))[0].abs().max().item() == 0
    with pytest.raises(ValueError, match="Class order"):
        create_data_loaders(str(out), class_names=names[::-1])
    manifest = out / "manifest.csv"
    with manifest.open() as f:
        rows = list(csv.DictReader(f))
    rows[-1]["group_id"] = rows[0]["group_id"]
    with manifest.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="multiple splits"):
        create_data_loaders(str(out))


def test_ham_requires_lesion_id(tmp_path):
    (tmp_path / "test.jpg").touch()
    (tmp_path / "HAM10000_metadata.csv").write_text("image_id,dx\ntest,nv\n")
    with pytest.raises(ValueError, match="lesion_id"):
        collect_ham10000_samples(tmp_path, None, None)


def test_reject_ambiguous_groups_and_duplicate_files(tmp_path):
    sample = Sample(tmp_path / "a.jpg", "a", "lesion")
    with pytest.raises(ValueError, match="Conflicting"):
        stratified_split([sample, Sample(tmp_path / "b.jpg", "b", "lesion")], RATIOS, 0)
    with pytest.raises(ValueError, match="Duplicate"):
        stratified_split([sample, sample], RATIOS, 0)


def test_predefined_folders_keep_their_original_partitions(tmp_path):
    for split in RATIOS:
        folder = tmp_path / split / "class1"
        folder.mkdir(parents=True)
        (folder / f"{split}.png").touch()
    samples, _ = collect_folder_samples(tmp_path)
    splits = stratified_split(samples, RATIOS, 0)
    for name, rows in splits.items():
        assert [s.path.stem for s in rows] == [name]


@pytest.mark.parametrize("bad", ["-1", "NaN", "inf"])
def test_invalid_ratios(bad):
    with pytest.raises(ValueError):
        parse_split(["train:7", "val:1", f"test:{bad}"])


def test_weights_and_scheduler_from_default_config():
    settings = yaml.safe_load(Path("configs/default.yaml").read_text())["training"]
    dataset = SimpleNamespace(samples=[(None, 0)] * 4 + [(None, 1)], class_names=["a", "b"])
    weights = training_weights(dataset, settings["class_weights"])
    assert weights[1] / weights[0] == 2
    dataset.class_names.append("c")
    with pytest.raises(ValueError, match="training examples"):
        training_weights(dataset, "inverse")
    model = build_model("resnet18", 2)
    opt = get_optimizer(model, "adamw", head_lr_multiplier=5)
    assert opt.param_groups[1]["lr"] == 5 * opt.param_groups[0]["lr"]
    scheduler = get_scheduler(opt, settings["scheduler"]["name"], **settings["scheduler"])
    assert isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau)


def test_trainer_uneven_validation_and_best_checkpoint(tmp_path):
    data = torch.tensor([[4.0, 0.0], [2.0, 0.0], [1.0, 0.0]])
    labels = torch.tensor([0, 0, 1])
    loader = DataLoader(TensorDataset(data, labels), batch_size=2)
    model = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.eye(2))
    trainer = Trainer(
        model,
        loader,
        loader,
        device="cpu",
        use_tensorboard=False,
        log_dir=tmp_path,
        checkpoint_dir=tmp_path,
    )
    loss, acc = trainer.validate()
    assert loss == pytest.approx(nn.functional.cross_entropy(data, labels).item())
    assert acc == pytest.approx(200 / 3)
    assert trainer.val_f1_macro == pytest.approx(0.4)
    trainer._save_checkpoint(0, loss, acc)
    trainer.val_f1_macro = 0.3
    trainer._save_checkpoint(1, 0.1, 90.0)
    assert torch.load(tmp_path / "best_model.pth", weights_only=True)["epoch"] == 0
    assert torch.load(tmp_path / "last.pth", weights_only=True)["epoch"] == 1


def test_temperature_scaling_reduces_validation_loss_without_changing_ranks():
    logits = np.array([[7, 0], [0, 7], [0, 7], [0, 7]])
    fit = fit_temperature(logits, np.array([0, 1, 1, 0]))
    assert fit["nll_after"] < fit["nll_before"]
    assert fit["temperature"] > 1
    np.testing.assert_array_equal(logits.argmax(1), (logits / fit["temperature"]).argmax(1))


def test_sparse_metrics_keep_class_order_and_undefined_aucs():
    calc = MetricsCalculator(["a", "b", "c"])
    true = np.array([0, 0])
    scores = np.array([[0.8, 0.1, 0.1], [0.2, 0.7, 0.1]])
    pred = scores.argmax(1)
    metrics = calc.calculate(true, pred, scores)
    stats = calc.calculate_per_class(true, pred, scores)
    assert metrics["ece"] == pytest.approx(0.45)
    assert "auc_macro" not in metrics and stats["a"]["auc"] is None
    assert stats["c"]["support"] == 0
    assert calc.get_confusion_matrix(true, pred).shape == (3, 3)
    assert "c" in calc.get_classification_report(true, pred)
    json.dumps(stats, allow_nan=False)


@pytest.mark.parametrize("tta", [False, True])
def test_export_respects_saved_metadata(tmp_path, tta):
    model = build_model("lightweight", 2)
    path = tmp_path / "model.pth"
    torch.save(
        dict(
            model_state_dict=model.state_dict(),
            architecture="lightweight",
            class_names=["b", "a"],
            num_classes=2,
            image_size=[48, 32],
            temperature=1.4,
            tta=tta,
            mean=[0.1] * 3,
            std=[0.5] * 3,
        ),
        path,
    )
    output = tmp_path / "model.ts"
    export(
        SimpleNamespace(
            model=str(path),
            config="configs/default.yaml",
            output=str(output),
            device="cpu",
            format="torchscript",
        )
    )
    metadata = json.loads(Path(str(output) + ".json").read_text())
    assert metadata["classes"] == ["b", "a"]
    assert metadata["image_size"] == [48, 32]
    assert metadata["temperature"] == 1.4
    assert metadata["tta"] is tta
    inputs = torch.rand(2, 3, 48, 32)
    source = load_checkpoint(path, "cpu")
    expected = source(inputs)
    if tta:
        expected = (
            expected
            + source(inputs.flip((-2,)))
            + source(inputs.flip((-1,)))
            + source(inputs.flip((-1, -2)))
        ) / 4
    torch.testing.assert_close(torch.jit.load(str(output))(inputs), expected)


def test_multi_view_lesions_are_balanced_across_folds(tmp_path):
    # A raw image deficit heuristic sends all large groups to training.
    samples = [
        Sample(tmp_path / f"{i}-{j}.jpg", "a", str(i))
        for i in range(100)
        for j in range(2 if i < 40 else 1)
    ]
    splits = stratified_split(samples, RATIOS, 0)
    for name, rows in splits.items():
        groups = {row.group_id for row in rows}
        assert len(rows) == round(RATIOS[name] * 140)
        assert abs(len(groups) - RATIOS[name] * 100) <= 1


def test_audit_checks_bytes_and_group_overlap_independently(tmp_path):
    from scripts.audit_data import audit

    samples = []
    for i, split in enumerate(RATIOS):
        path = tmp_path / f"{i}.jpg"
        path.write_bytes(b"identical" if i in (0, 1) else b"different")
        samples.append(Sample(path, "a", str(i), split))
    out = tmp_path / "out"
    materialize_dataset(stratified_split(samples, RATIOS, 42), out, ["a"], "copy", False)
    report = audit(out)
    assert report["identical_images_in_multiple_splits"] == 1
    assert report["groups_in_multiple_splits"] == 0
    assert report["duplicate_copies"] == 1


def test_cluster_bootstrap_resamples_whole_lesions_and_is_seeded():
    from src.evaluation.metrics import grouped_intervals

    # Each lesion has a correct and an incorrect image. All cluster
    # bootstrap samples must therefore have exactly 50% accuracy.
    args = ([0, 0, 1, 1], [0, 1, 0, 1], ["a", "a", "b", "b"], ["x", "y", "z"])
    intervals = grouped_intervals(*args, draws=100, seed=0)
    assert intervals == grouped_intervals(*args, draws=100, seed=0)
    assert intervals["accuracy"] == [0.5, 0.5]
    assert intervals["groups"] == 2
    assert intervals["recall"]["z"] is None


def test_bootstrap_changes_are_paired_by_lesion():
    from src.evaluation.metrics import grouped_intervals

    truth, preds = [0, 0, 1, 1], [0, 0, 1, 0]
    args = (truth, preds, ["a", "a", "b", "c"], ["x", "y", "z"])
    intervals = grouped_intervals(*args, draws=100, seed=0, baseline=preds)
    assert intervals["accuracy"][0] < intervals["accuracy"][1]
    assert intervals["paired_change"]["accuracy"] == [0, 0]
    assert intervals["paired_change"]["f1_macro"] == [0, 0]
    assert intervals["paired_change"]["recall"]["z"] is None
    worse = grouped_intervals(*args, draws=100, seed=0, baseline=truth)
    assert worse["paired_change"]["accuracy"][0] < 0
    assert worse["paired_change"]["accuracy"][1] <= 0
    with pytest.raises(ValueError, match="Baseline"):
        grouped_intervals(*args, baseline=[0])


@pytest.mark.parametrize("tta", [False, True])
def test_train_calibrate_and_serve_without_external_weights(tmp_path, tta):
    """Exercise the real scripts on a tiny local dataset with two custom labels."""
    from fastapi.testclient import TestClient
    from scripts.evaluate import main as evaluate
    from scripts.train import main as train
    from src.inference.api import create_app

    config = yaml.safe_load(Path("configs/default.yaml").read_text())
    labels = ["a", "b"]
    config["data"].update(classes=labels, num_classes=2, image_size=[32, 32])
    config["training"].update(epochs=1, batch_size=4, use_tensorboard=False)
    config["model"].update(architecture="lightweight", pretrained=False)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))

    samples = []
    for i, label in enumerate(labels):
        for j in range(10):
            path = tmp_path / f"{label}_{j}.png"
            Image.new("RGB", (32, 32), (100 * i, j, 30)).save(path)
            samples.append(Sample(path, label, f"{label}_{j}"))
    dataset = tmp_path / "grouped"
    materialize_dataset(stratified_split(samples, RATIOS, 42), dataset, labels, "copy", False)
    common = dict(config=config_path, device="cpu", data_dir=str(dataset), workers=0)
    train(SimpleNamespace(**common, seed=0, log_dir=tmp_path, checkpoint_dir=tmp_path))
    calibrated = tmp_path / "calibrated.pth"
    if tta:
        validation = SimpleNamespace(
            **common,
            batch_size=4,
            model=tmp_path / "best_model.pth",
            calibrate_to=None,
            tta=True,
            validation_only=True,
            output_dir=tmp_path,
        )
        with patch("scripts.evaluate.ModelEvaluator.evaluate", side_effect=AssertionError):
            evaluate(validation)
        assert not (tmp_path / "evaluation_results.json").exists()
        validation.validation_only = False
        with pytest.raises(ValueError, match="refit"):
            evaluate(validation)
    evaluate(
        SimpleNamespace(
            **common,
            batch_size=4,
            model=tmp_path / "best_model.pth",
            output_dir=tmp_path,
            calibrate_to=calibrated,
            tta=tta,
            compare_to=tmp_path / "best_model.pth" if tta else None,
            no_plots=True,
        )
    )
    report = json.loads((tmp_path / "evaluation_results.json").read_text())
    with TestClient(create_app(calibrated, device="cpu", sample_dir=False)) as client:
        info = client.get("/model_info").json()
        assert info["classes"] == labels
        assert info["evaluation"]["intervals"] == report["intervals"]
        if tta:
            assert "paired_change" in report["intervals"]
            assert not info["evaluation"]["baseline"]["tta"]
            assert "predictions" not in info["evaluation"]["baseline"]
        assert info["evaluation"]["confusion_matrix"] == report["confusion_matrix"]
        assert info["evaluation"]["review"] == report["review"]
        assert "flagged" not in info["evaluation"]
        assert info["tta"] is tta
        assert info["calibration"]["samples"] == 4
        response = client.post(
            "/predict", files={"file": ("input.png", samples[0].path.read_bytes())}
        )
        assert response.json()["result"]["class"] in labels
        assert len(response.json()["result"]["view_predictions"]) == (4 if tta else 1)


def test_macos_worker_keeps_pipes_out_of_child_executables(monkeypatch, tmp_path):
    import os
    from src.data import loader

    read_fd, write_fd = os.pipe()
    try:
        os.set_inheritable(read_fd, True)
        os.set_inheritable(write_fd, True)
        with (tmp_path / "ordinary").open("w") as regular:
            os.set_inheritable(regular.fileno(), True)
            fds = ["0", "1", "2", str(read_fd), str(write_fd), str(regular.fileno()), "999999"]
            monkeypatch.setattr(loader.os, "listdir", lambda path: fds)
            monkeypatch.setattr(loader.sys, "platform", "darwin")
            loader._init_worker(0)
            assert os.get_inheritable(regular.fileno())
        assert not os.get_inheritable(read_fd)
        assert not os.get_inheritable(write_fd)
        os.write(write_fd, b"x")
        assert os.read(read_fd, 1) == b"x"
    finally:
        os.close(read_fd)
        os.close(write_fd)
