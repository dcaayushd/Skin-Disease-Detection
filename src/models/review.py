"""Class-specific review cutoffs learned from grouped validation images."""

import math

import numpy as np


def fit_review_policy(probabilities, labels, group_ids, classes, target):
    """Use the lowest true-class score per lesion to avoid counting repeated views twice.

    A cutoff is the largest observed value retaining at least the requested fraction
    of validation lesions. The same split is also used for model selection and
    temperature scaling, so this is an empirical review rule with no coverage guarantee.
    """
    if isinstance(target, bool) or not 0 < target <= 1:
        raise ValueError("Review coverage must be in (0, 1].")
    if not len(classes) or len(set(classes)) != len(classes):
        raise ValueError("Expected distinct class names.")
    scores = np.asarray(probabilities)
    labels = np.asarray(labels)
    if group_ids is None or not len(group_ids) or not all(group_ids):
        raise ValueError("Review calibration requires complete validation group IDs.")
    if scores.shape != (len(group_ids), len(classes)) or labels.shape != (len(group_ids),):
        raise ValueError("Provide one label and score vector per validation image.")
    if (
        not np.isfinite(scores).all()
        or scores.min() < 0
        or scores.max() > 1
        or not np.allclose(scores.sum(axis=1), 1, atol=1e-6)
    ):
        raise ValueError("Invalid validation probabilities.")
    if (
        not np.issubdtype(labels.dtype, np.integer)
        or labels.min() < 0
        or labels.max() >= len(classes)
    ):
        raise ValueError("Invalid validation labels.")
    groups, indices = np.unique(group_ids, return_inverse=True)
    group_labels = np.empty(len(groups), dtype=int)
    group_labels[indices] = labels
    if not np.array_equal(group_labels[indices], labels):
        raise ValueError("Conflicting labels for a validation lesion.")
    worst = np.ones(len(groups))
    np.minimum.at(worst, indices, scores[np.arange(len(labels)), labels])
    cutoffs, support = {}, {}
    for i, name in enumerate(classes):
        values = np.sort(worst[group_labels == i])
        if not len(values):
            raise ValueError(f"No validation lesions for {name}.")
        support[name] = len(values)
        cutoffs[name] = float(values[len(values) - math.ceil(target * len(values))])
    return dict(target=float(target), cutoffs=cutoffs, validation_lesions=support)


def validate_policy(policy, classes):
    """Reject partial, reordered or non-finite deployment metadata."""
    if policy is None:
        return
    if (
        not isinstance(policy, dict)
        or not isinstance(policy.get("cutoffs"), dict)
        or list(policy["cutoffs"]) != list(classes)
        or not all(type(v) in (int, float) and 0 <= v <= 1 for v in policy["cutoffs"].values())
        or not isinstance(policy.get("validation_lesions"), dict)
        or list(policy["validation_lesions"]) != list(classes)
        or not all(type(v) is int and v > 0 for v in policy["validation_lesions"].values())
        or type(policy.get("target")) not in (int, float)
        or not 0 < policy["target"] <= 1
    ):
        raise ValueError("Invalid review policy or class order.")


def candidate_mask(probabilities, policy):
    """Include the leading class and all classes attaining their own cutoff."""
    cutoffs = probabilities.new_tensor(list(policy["cutoffs"].values()))
    mask = probabilities >= cutoffs
    mask.scatter_(1, probabilities.argmax(dim=1, keepdim=True), True)
    return mask
