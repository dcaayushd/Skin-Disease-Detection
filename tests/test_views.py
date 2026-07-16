"""Orientation checks with deterministic predictions and known spatial evidence."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from scripts.train import create_model, main as train
from src.data.transforms import get_train_transforms
from src.evaluation.evaluator import ModelEvaluator
from src.models.attribution import grad_cam
from src.models.views import score_views, view_logits


class CornerModel(nn.Module):
    """A simple classifier whose highest class depends on the top left pixel."""

    tta = True
    temperature = 2.0

    def __init__(self):
        super().__init__()
        self.features = nn.Identity()

    def forward(self, inputs):
        pixel = self.features(inputs)[:, 0, 0, 0]
        return torch.stack([pixel, -pixel], dim=1)


def test_four_view_order_and_calibration_after_averaging():
    inputs = torch.tensor([[[[8, 2], [1, -3]]], [[[-5, -5], [-5, -5]]]], dtype=torch.float)
    views = view_logits(CornerModel(), inputs)
    assert views.shape == (4, 2, 2)
    assert views[:, 0, 0].tolist() == [8, 2, 1, -3]
    probs, votes, low, disagreement = score_views(views, 2)
    torch.testing.assert_close(probs, torch.tensor([[1.0, -1.0], [-2.5, 2.5]]).softmax(1))
    assert votes.tolist() == [[0, 0, 0, 1], [1, 1, 1, 1]]
    assert low.tolist() == [False, False]
    assert disagreement.tolist() == [True, False]
    assert score_views(views, 2, threshold=0.9)[2].tolist() == [True, False]
    with pytest.raises(ValueError, match="non-finite"):
        score_views(views * float("nan"), 1)


def test_grad_cam_targets_ensemble_and_aligns_flipped_maps():
    model = CornerModel()
    # The first view chooses class 1, but the aggregate chooses class 0.
    inputs = torch.tensor([[[[-2.0, 6.0, 1.0], [3.0, 0.0, 2.0]]]])
    logits, grid = grad_cam(model, inputs)
    assert logits.argmax().item() == 0
    torch.testing.assert_close(grid, inputs[0, 0].relu() / 6)
    for dims in [(-2,), (-1,), (-2, -1)]:
        flipped, flipped_grid = grad_cam(model, inputs.flip(dims))
        torch.testing.assert_close(flipped, logits)
        torch.testing.assert_close(flipped_grid, grid.flip(dims))
    assert not model.features._forward_hooks


def test_review_counts_cover_errors_without_double_counting():
    inputs = torch.tensor(
        [[[[8, 2], [1, -3]]], [[[-5, -5], [-5, -5]]], [[[2, 1], [2, 1]]]], dtype=torch.float
    )
    loader = DataLoader(TensorDataset(inputs, torch.tensor([1, 0, 0])), batch_size=2)
    evaluator = ModelEvaluator(CornerModel(), "cpu", ["a", "b"])
    report = evaluator.evaluate(loader, return_predictions=True)
    assert report["flagged"] == [True, False, False]
    assert report["review"] == {
        "threshold": 0.5,
        "flagged": 1,
        "flagged_errors": 1,
        "unflagged_errors": 1,
        "low_score": 0,
        "disagreement": 1,
    }
    assert report["confusion_matrix"] == [[1, 1], [1, 0]]
    assert [row["index"] for row in evaluator.get_top_errors(loader)] == [1, 0]


def test_fine_tune_checks_label_order_preserves_weights_and_drops_calibration(tmp_path):
    config = {
        "data": {"classes": ["a", "b"], "num_classes": 2, "image_size": [32, 32]},
        "model": {"architecture": "lightweight", "pretrained": False},
    }
    original = create_model(config, "cpu")
    path = tmp_path / "initial.pth"
    torch.save(
        dict(
            model_state_dict=original.state_dict(),
            epoch=3,
            initial_epoch=7,
            architecture=original.architecture,
            class_names=original.class_names,
            mean=original.mean,
            std=original.std,
            temperature=3.2,
            tta=True,
        ),
        path,
    )
    model = create_model(config, "cpu", path)
    torch.testing.assert_close(model.state_dict(), original.state_dict())
    assert model.initial_epoch == 11
    assert getattr(model, "temperature", 1) == 1
    assert not getattr(model, "tta", False)
    config["data"]["classes"] = ["b", "a"]
    with pytest.raises(ValueError, match="class_names"):
        create_model(config, "cpu", path)


def test_prevent_overwriting_warm_start_and_invalid_crop(tmp_path):
    with pytest.raises(ValueError, match="separate"):
        train(
            SimpleNamespace(
                config="configs/default.yaml",
                init_from=tmp_path / "best_model.pth",
                log_dir=None,
                checkpoint_dir=tmp_path,
            )
        )
    with pytest.raises(ValueError, match="min_crop_area"):
        get_train_transforms(config={"min_crop_area": -0.1})


def test_overlapping_review_flags_count_a_sample_once():
    class ThreeClasses(CornerModel):
        def forward(self, inputs):
            return torch.nn.functional.pad(super().forward(inputs), (0, 1))

    images = torch.tensor([[[[0.1, 0.1], [-0.1, 0.1]]]])
    loader = DataLoader(TensorDataset(images, torch.tensor([2])))
    result = ModelEvaluator(ThreeClasses(), "cpu", ["a", "b", "c"]).evaluate(loader)
    assert result["review"]["disagreement"] == result["review"]["low_score"] == 1
    assert result["review"]["flagged"] == result["review"]["flagged_errors"] == 1
    assert result["per_class"]["c"]["unflagged_errors"] == 0
