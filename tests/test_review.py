"""Regression tests for group-aware learning, candidate lists and attribution."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from scripts.train import training_weights
from src.data.loader import LesionSampler
from src.data.transforms import get_train_transforms
from src.evaluation.calibration import calibrate
from src.evaluation.evaluator import ModelEvaluator
from src.evaluation.metrics import MetricsCalculator, reliability_bins
from src.models.attribution import explain_views, grad_cam
from src.models.review import candidate_mask, fit_review_policy, validate_policy
from src.models.runtime import build_model


def toy_dataset():
    return SimpleNamespace(
        samples=[(str(i), label) for i, label in enumerate([0, 0, 0, 1, 1, 0])],
        group_ids=["a", "b", "a", "c", "c", "a"],
        class_names=["first", "second"],
    )


def test_each_lesion_contributes_once_and_rotates_through_photos():
    dataset = toy_dataset()
    sampler = LesionSampler(dataset, seed=7)
    selections = []
    for epoch in range(6):
        sampler.set_epoch(epoch)
        chosen = list(sampler)
        selections.append(chosen)
        assert sorted(dataset.group_ids[i] for i in chosen) == ["a", "b", "c"]
    assert set().union(*selections[:3]) == set(range(6))
    restored = LesionSampler(dataset, seed=7)
    restored.set_epoch(4)
    assert list(restored) == selections[4]
    weights = training_weights(dataset, {"inverse_power": 0.75}, labels=sampler.labels)
    assert weights[1] / weights[0] == pytest.approx(2**0.75)
    with pytest.raises(ValueError, match="inverse_power"):
        training_weights(dataset, {"inverse_power": 1.1})


def test_bad_lesion_metadata_is_rejected():
    dataset = toy_dataset()
    dataset.group_ids[3] = "a"
    with pytest.raises(ValueError, match="Inconsistent"):
        LesionSampler(dataset)
    del dataset.group_ids
    with pytest.raises(ValueError, match="grouped manifest"):
        LesionSampler(dataset)
    with pytest.raises(ValueError, match="square"):
        get_train_transforms((16, 32), config={"quarter_turn": True})


def test_cutoffs_use_worst_view_per_lesion_and_include_ties():
    # Group 'a' has two strong views and one weak one. It contributes just 0.10.
    scores = np.array(
        [[0.99, 0.01], [0.95, 0.05], [0.1, 0.9], [0.6, 0.4], [0.8, 0.2], [0.65, 0.35], [0.4, 0.6]]
    )
    policy = fit_review_policy(scores, [0, 0, 0, 0, 0, 1, 1], list("aaabcde"), ["a", "b"], 0.66)
    assert policy["cutoffs"] == {"a": 0.6, "b": 0.35}
    assert policy["validation_lesions"] == {"a": 3, "b": 2}
    samples = torch.tensor([[0.6, 0.4], [0.65, 0.35], [0.7, 0.3], [0.51, 0.49]])
    masks = candidate_mask(samples, policy)
    assert masks.tolist() == [[True, True], [True, True], [True, False], [True, True]]
    validate_policy(policy, ["a", "b"])
    with pytest.raises(ValueError, match="order"):
        validate_policy(policy, ["b", "a"])
    for patch in (
        {"validation_lesions": {"a": 0, "b": 1}},
        {"target": True},
        {"cutoffs": {"a": float("nan"), "b": 0.1}},
        {"validation_lesions": None},
    ):
        with pytest.raises(ValueError, match="policy"):
            validate_policy({**policy, **patch}, ["a", "b"])
    with pytest.raises(ValueError, match="probabilities"):
        fit_review_policy(scores / 2, [0, 0, 0, 0, 0, 1, 1], list("aaabcde"), ["a", "b"], 0.66)


@pytest.mark.parametrize(
    "bad",
    [
        (["x", "x"], [0, 1], 0.9, "Conflicting"),
        (["x", "y"], [0, 0], 0.9, "No validation"),
        (None, [0, 1], 0.9, "group IDs"),
        (["x", "y"], [0, 1], 0, "coverage"),
        (["x", "y"], [0, 1], 1.1, "coverage"),
        (["x", "y"], [0, 2], 1, "labels"),
    ],
)
def test_bad_cutoff_inputs(bad):
    groups, labels, target, message = bad
    with pytest.raises(ValueError, match=message):
        fit_review_policy(np.eye(2), labels, groups, ["a", "b"], target)


def test_review_only_changes_flags_and_reports_empirical_coverage():
    model = nn.Identity()
    model.class_names = ["a", "b"]
    data = TensorDataset(
        torch.log(torch.tensor([[0.9, 0.1], [0.8, 0.2], [0.4, 0.6], [0.99, 0.01]])),
        torch.tensor([0, 1, 1, 1]),
    )
    data.group_ids = ["x", "y", "y", "z"]
    loader = DataLoader(data, batch_size=2)
    evaluator = ModelEvaluator(model, "cpu", model.class_names)
    original = evaluator.evaluate(loader, True)
    model.review_policy = {"cutoffs": {"a": 0.8, "b": 0.15}}
    reviewed = evaluator.evaluate(loader, True)
    assert reviewed["predictions"] == original["predictions"]
    assert reviewed["metrics"] == original["metrics"]
    assert reviewed["flagged"] == [False, True, False, False]
    assert reviewed["review"]["original_flagged"] == 0
    assert reviewed["review"]["unflagged_errors"] == 1
    assert reviewed["review"]["lesion_coverage"] == pytest.approx(2 / 3)
    assert reviewed["review"]["label_coverage"] == 0.75
    assert reviewed["per_class"]["b"]["included"] == 2
    assert reviewed["per_class"]["b"]["candidate_count"] == 2
    assert reviewed["per_class"]["a"]["candidate_count"] == 3
    with pytest.raises(ValueError, match="sequential"):
        calibrate(model, DataLoader(data, shuffle=True), "cpu", review_coverage=0.9)


@pytest.mark.parametrize("tta", [True, False])
def test_all_maps_equal_individual_targets_with_one_forward(tta):
    model = build_model("lightweight", 3).eval()
    model.tta = tta
    inputs = torch.rand(1, 3, 48, 48)
    calls = []
    hook = model.register_forward_hook(lambda *args: calls.append(1))
    try:
        views, maps = explain_views(model, inputs, all_classes=True)
    finally:
        hook.remove()
    assert calls == [1]
    assert maps.shape[0] == 3
    for label in range(3):
        logits, single = grad_cam(model, inputs, label)
        torch.testing.assert_close(single, maps[label])
        torch.testing.assert_close(logits, views.mean(0))
    assert not model.features._forward_hooks
    assert all(p.grad is None for p in model.parameters())


def test_freezing_resnet_blocks_preserves_batchnorm_during_training():
    model = build_model("resnet18", 2)
    model.freeze_early_blocks(2)
    model.eval()
    model.train()
    base = model.base_model
    assert not base.bn1.training and not base.layer1.training
    assert not any(p.requires_grad for p in base.layer1.parameters())
    assert base.layer2.training and base.fc.training
    assert all(p.requires_grad for p in base.layer2.parameters())
    with pytest.raises(ValueError, match="freeze_blocks"):
        model.freeze_early_blocks(6)
    model.freeze_early_blocks(0)
    assert base.bn1.training and base.layer1.training
    assert all(p.requires_grad for p in base.layer1.parameters())


def test_lesion_pooling_averages_scores_instead_of_counting_repeated_labels():
    calc = MetricsCalculator(["a", "b"])
    labels = np.array([0, 0, 1, 0])
    scores = np.array([[0.4, 0.6], [0.45, 0.55], [0.1, 0.9], [0.99, 0.01]])
    pooled = calc.pool_lesions(labels, scores, list("aaba"))
    assert pooled["samples"] == 2
    assert pooled["repeated"] == 1
    assert pooled["metrics"]["accuracy"] == 1.0
    assert pooled["confusion_matrix"] == [[1, 0], [0, 1]]
    assert calc.pool_lesions(labels, scores, list("aaaa")) is None
    with pytest.raises(ValueError, match="group ID"):
        calc.pool_lesions(labels, scores, list("aa"))


def test_reliability_table_accounts_for_each_score_and_reconstructs_ece():
    labels = np.array([0, 1, 0, 1])
    scores = np.array([[1.0, 0.0], [0.9, 0.1], [0.6, 0.4], [0.5, 0.5]])
    preds = scores.argmax(1)
    table = reliability_bins(labels, preds, scores)
    assert sum(row["samples"] for row in table) == 4
    assert sum(row["correct"] for row in table) == 2
    assert table[-1]["upper"] == table[-1]["confidence"] == 1
    metrics = MetricsCalculator(["a", "b"]).calculate(labels, preds, scores)
    error = sum(abs(r["accuracy"] - r["confidence"]) * r["samples"] for r in table)
    assert error / len(labels) == pytest.approx(metrics["ece"])
