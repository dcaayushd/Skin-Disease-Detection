"""Exercise epoch-boundary recovery without a dataset or external weights."""

import csv
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from scripts.train import main as train
from src.data.loader import split_signature
from src.training.callbacks import CSVLogger, EarlyStopping
from src.training.trainer import Trainer


def make_trainer(directory, seed, steps=12):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Dropout(0.3), nn.Linear(8, 2))
    model.class_names = ["a", "b"]
    model.initial_epoch = 10
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=0.01, total_steps=steps)
    data = TensorDataset(torch.arange(48).view(12, 4).float() / 48, torch.arange(12) % 2)
    train_loader = DataLoader(
        data, batch_size=3, shuffle=True, generator=torch.Generator().manual_seed(seed)
    )
    val_loader = DataLoader(data, batch_size=6)
    training = Trainer(
        model,
        train_loader,
        val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        log_dir=directory,
        checkpoint_dir=directory,
        use_tensorboard=False,
        device="cpu",
        callbacks=[EarlyStopping(patience=10), CSVLogger(directory / "metrics.csv")],
    )
    training.run_settings = {"freeze_blocks": 0, "batch_size": 3}
    return training


def test_resumed_cpu_training_matches_uninterrupted_with_dropout_and_shuffle(tmp_path):
    reference = make_trainer(tmp_path / "full", 27)
    reference.train(epochs=3)
    interrupted = make_trainer(tmp_path / "split", 27)
    interrupted.train(epochs=1)
    # Capture optimizer state, then simulate damaged trailing log output.
    original = torch.load(tmp_path / "split" / "last.pth", weights_only=True)
    (tmp_path / "split" / "metrics.csv").write_text("partial")
    resumed = make_trainer(tmp_path / "split", 123)
    resumed.load_checkpoint(tmp_path / "split" / "last.pth")
    assert resumed.current_epoch == 1
    assert resumed.global_step == 4
    assert resumed.model.initial_epoch == 10
    assert (
        resumed.optimizer.param_groups[0]["lr"]
        == original["optimizer_state_dict"]["param_groups"][0]["lr"]
    )
    resumed.train(epochs=3, start_epoch=resumed.current_epoch)
    torch.testing.assert_close(
        reference.model.state_dict(), resumed.model.state_dict(), rtol=0, atol=0
    )
    assert reference.history == resumed.history
    assert reference.best_f1 == resumed.best_f1
    assert (tmp_path / "split" / "metrics.csv").read_bytes() == (
        tmp_path / "full" / "metrics.csv"
    ).read_bytes()
    assert reference.callbacks[0].counter == resumed.callbacks[0].counter
    with (tmp_path / "split" / "metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [row["epoch"] for row in rows] == ["0", "1", "2"]
    assert [float(row["lr"]) for row in rows] == resumed.history["learning_rate"]


def test_invalid_resume_never_restarts_a_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="last.pth"):
        train(
            SimpleNamespace(
                resume=True, config="configs/lesion.yaml", log_dir=None, checkpoint_dir=tmp_path
            )
        )
    trainer = make_trainer(tmp_path, 12)
    trainer.train(epochs=1)
    path = tmp_path / "last.pth"
    mismatch = make_trainer(tmp_path, 22)
    mismatch.model.class_names.reverse()
    with pytest.raises(ValueError, match="class_names"):
        mismatch.load_checkpoint(path)
    changed = make_trainer(tmp_path, 22)
    changed.run_settings["batch_size"] = 2
    with pytest.raises(ValueError, match="settings"):
        changed.load_checkpoint(path)
    with pytest.raises(ValueError, match="OneCycleLR"):
        make_trainer(tmp_path, 22, steps=16).load_checkpoint(path)
    torch.save(dict(model_state_dict=trainer.model.state_dict()), tmp_path / "inference.pth")
    with pytest.raises(ValueError, match="optimizer"):
        trainer.load_checkpoint(tmp_path / "inference.pth")


def test_resume_checks_ordered_assignments_even_when_sizes_match(tmp_path):
    def split(root, names):
        return SimpleNamespace(
            root=root, samples=[(root / name, 0) for name in names], group_ids=["group1", "group2"]
        )

    first = split(tmp_path, ["a.jpg", "b.jpg"])
    other = split(tmp_path, ["c.jpg", "d.jpg"])
    original = split_signature(first, other)
    assert original == split_signature(split(tmp_path / "moved", ["a.jpg", "b.jpg"]), other)
    first.group_ids.reverse()
    assert original != split_signature(first, other)
    first.group_ids.reverse()
    first.samples[0], other.samples[0] = other.samples[0], first.samples[0]
    changed = split_signature(first, other)
    assert original != changed
    trainer = make_trainer(tmp_path, 12)
    trainer.model.split_signature = original
    trainer.train(epochs=1)
    trainer.model.split_signature = changed
    with pytest.raises(ValueError, match="assignments"):
        trainer.load_checkpoint(tmp_path / "last.pth")
