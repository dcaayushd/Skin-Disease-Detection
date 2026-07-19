"""Round-trip a complete calibrated ensemble without external weights or test data."""

import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from scripts import evaluate
from src.inference.predictor import SkinDiseasePredictor
from src.models.attribution import explain_views
from src.models.ensemble import EnsembleModel
from src.models.runtime import blend_checkpoints, build_model, load_checkpoint
from src.models.views import view_logits


def _checkpoint(path, seed):
    torch.manual_seed(seed)
    net = build_model("lightweight", 2)
    torch.save(
        dict(
            architecture="lightweight",
            class_names=["a", "b"],
            num_classes=2,
            mean=[0.0] * 3,
            std=[1.0] * 3,
            image_size=(32, 32),
            epoch=seed,
            temperature=2.5,
            model_state_dict=net.state_dict(),
        ),
        path,
    )
    return load_checkpoint(path, "cpu")


def test_blend_calibrates_once_exports_only_aggregates_and_reloads(tmp_path, monkeypatch):
    file1, file2 = tmp_path / "first.pth", tmp_path / "second.pth"
    a, b = _checkpoint(file1, 1), _checkpoint(file2, 3)
    images = torch.rand(10, 3, 32, 32)
    validation = TensorDataset(images[:4], torch.tensor([0, 1, 0, 1]))
    validation.group_ids = list("abcd")
    test = TensorDataset(images[4:], torch.tensor([0, 1, 0, 1, 1, 0]))
    test.group_ids = list("efghhi")
    monkeypatch.setattr(
        evaluate,
        "create_data_loaders",
        lambda **kwargs: (
            None,
            DataLoader(validation, batch_size=2),
            DataLoader(test, batch_size=3),
        ),
    )
    args = SimpleNamespace(
        model=file1,
        blend_with=file2,
        config="configs/default.yaml",
        device="cpu",
        review_coverage=0.9,
        tta=True,
        workers=0,
        batch_size=2,
        data_dir=None,
        compare_to=file1,
        calibrate_to=tmp_path / "combo.pth",
        output_dir=tmp_path,
        no_plots=True,
        reference_json=tmp_path / "report.json",
    )
    evaluate.main(args)
    info = json.loads(args.reference_json.read_text())
    assert info["members"] == [
        {"architecture": "lightweight", "epoch": 2},
        {"architecture": "lightweight", "epoch": 4},
    ]
    assert info["calibration"]["samples"] == 4
    assert info["evaluation"]["samples"] == 6
    assert info["evaluation"]["intervals"]["groups"] == 5
    assert info["review_policy"]["validation_lesions"] == {"a": 2, "b": 2}
    assert not set(info["evaluation"]) & {"labels", "probabilities", "predictions", "flagged"}
    assert str(tmp_path) not in args.reference_json.read_text()
    # Recreate on a deployment host which lacks either of the original checkpoints.
    file1.unlink()
    file2.unlink()
    predictor = SkinDiseasePredictor(args.calibrate_to, device="cpu")
    a.tta = b.tta = True
    expected = (view_logits(a, images) + view_logits(b, images)) / 2
    model = predictor.model
    torch.testing.assert_close(view_logits(model, images), expected)
    probs = (expected.mean(0) / info["temperature"]).softmax(1)
    torch.testing.assert_close(model.predict_proba(images), probs)
    predicted = predictor.predict_tensors(images)
    for result, row in zip(predicted, probs, strict=True):
        assert list(result["probabilities"].values()) == pytest.approx(row.tolist())
    views, maps = explain_views(model, images[:1], all_classes=True)
    assert maps.shape[0] == 2
    torch.testing.assert_close(views, expected[:, :1])
    assert all(not m.features._forward_hooks for m in model.models)


def test_blend_rejects_different_coordinates_and_view_settings(tmp_path):
    a, b = _checkpoint(tmp_path / "a", 1), _checkpoint(tmp_path / "b", 2)
    b.tta = True
    with pytest.raises(ValueError, match="views"):
        blend_checkpoints(a, b)
    ensemble = blend_checkpoints(a, b, tta=True)
    with pytest.raises(ValueError, match="individual"):
        blend_checkpoints(a, ensemble, tta=True)
    b.class_names.reverse()
    with pytest.raises(ValueError, match="class_names"):
        blend_checkpoints(a, b, tta=True)
    b.class_names.reverse()
    b.mean[0] = 0.25
    with pytest.raises(ValueError, match="mean"):
        blend_checkpoints(a, b, tta=True)


def test_blended_attribution_accounts_for_both_models_before_rectification():
    class Channel(nn.Module):
        def __init__(self, index):
            super().__init__()
            self.index = index
            self.features = nn.Conv2d(2, 1, 1, bias=False)
            with torch.no_grad():
                self.features.weight.zero_()
                self.features.weight[0, index] = 1

        def forward(self, x):
            score = self.features(x).mean((1, 2, 3)) * (1 if self.index == 0 else -1)
            return torch.stack([score, -score], dim=1)

    blend = EnsembleModel([Channel(0), Channel(1)], strategy="mean_logits")
    blend.tta = True
    image = torch.tensor([[[[3.0, 4.0], [1.0, 0.0]], [[1.0, 3.0], [0.0, 2.0]]]])
    _, maps = explain_views(blend, image, all_classes=True)
    delta = image[0, 0] - image[0, 1]
    torch.testing.assert_close(maps[0], delta.relu() / delta.max())
    torch.testing.assert_close(maps[1], (-delta).relu() / (-delta).max())
    with pytest.raises(IndexError):
        explain_views(blend, image, class_index=10)
    assert all(not m.features._forward_hooks for m in blend.models)


def test_validation_only_skips_test_samples_and_rejects_output_collisions(tmp_path, monkeypatch):
    first, second = tmp_path / "a.pth", tmp_path / "b.pth"
    _checkpoint(first, 1)
    _checkpoint(second, 2)
    data = TensorDataset(torch.rand(4, 3, 32, 32), torch.tensor([0, 1, 1, 0]))
    data.group_ids = list("abcd")

    def loaders(**kwargs):
        # Any attempt to read a test example or even its length would fail.
        return None, DataLoader(data, batch_size=2), None

    monkeypatch.setattr(evaluate, "create_data_loaders", loaders)
    args = SimpleNamespace(
        config="configs/default.yaml",
        device="cpu",
        model=first,
        blend_with=second,
        data_dir=None,
        validation_only=True,
        review_coverage=0.90,
        batch_size=2,
        workers=0,
        tta=True,
        output_dir=tmp_path,
        calibrate_to=None,
    )
    evaluate.main(args)
    assert set(tmp_path.iterdir()) == {first, second}
    args.validation_only = False
    with pytest.raises(ValueError, match="calibrate-to"):
        evaluate.main(args)
    args.calibrate_to = second
    with pytest.raises(ValueError, match="separate"):
        evaluate.main(args)
    args.calibrate_to = tmp_path / "deployment.pth"
    args.reference_json = tmp_path / "evaluation_results.json"
    with pytest.raises(ValueError, match="aggregate"):
        evaluate.main(args)
