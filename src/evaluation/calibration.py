"""Post-hoc temperature scaling. Call only with the validation split."""

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from sklearn.metrics import f1_score, recall_score

from ..models.review import fit_review_policy
from ..models.views import view_logits


def fit_temperature(logits, labels):
    """Minimize validation negative log likelihood with one positive scalar."""
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels)
    if logits.ndim != 2 or not len(logits) or labels.shape != (len(logits),):
        raise ValueError("Expected nonempty N x C logits and N labels.")
    if not np.isfinite(logits).all() or labels.min() < 0 or labels.max() >= logits.shape[1]:
        raise ValueError("Invalid logits or labels.")

    def nll(temperature):
        scores = logits / temperature
        return float(np.mean(logsumexp(scores, axis=1) - scores[np.arange(len(scores)), labels]))

    result = minimize_scalar(nll, bounds=(0.05, 10.0), method="bounded")
    before = nll(1.0)
    temperature = float(result.x) if result.success and result.fun < before else 1.0
    return dict(
        temperature=temperature, samples=len(labels), nll_before=before, nll_after=nll(temperature)
    )


@torch.inference_mode()
def calibrate(model, val_loader, device, *, review_coverage=None):
    model.eval()
    logits, targets = [], []
    for images, labels in val_loader:
        logits.append(view_logits(model, images.to(device)).cpu())
        targets.append(labels)
    views = torch.cat(logits, dim=1).numpy()
    labels = torch.cat(targets).numpy()
    return calibrate_views(model, val_loader, views, labels, review_coverage=review_coverage)


def calibrate_views(model, val_loader, views, labels, *, review_coverage=None):
    """Calibrate precomputed logits from the same ordered validation loader."""
    scores = views.mean(axis=0)
    model.calibration = fit_temperature(scores, labels)
    if len(views) > 1:
        model.calibration["single_nll_after"] = fit_temperature(views[0], labels)["nll_after"]
    for key, raw in [("single_f1_macro", views[0]), ("f1_macro", scores)]:
        model.calibration[key] = float(
            f1_score(
                labels,
                raw.argmax(axis=1),
                average="macro",
                labels=range(raw.shape[1]),
                zero_division=0,
            )
        )
    model.temperature = model.calibration["temperature"]
    recalls = recall_score(
        labels, scores.argmax(1), labels=range(scores.shape[1]), average=None, zero_division=0
    )
    model.calibration["recall_macro"] = float(recalls.mean())
    model.calibration["recall"] = dict(zip(model.class_names, recalls.tolist()))
    model.review_policy = None
    if review_coverage is not None:
        if not isinstance(val_loader.sampler, torch.utils.data.SequentialSampler):
            raise ValueError("Review calibration requires sequential validation images.")
        probabilities = torch.softmax(torch.from_numpy(scores) / model.temperature, dim=1)
        model.review_policy = fit_review_policy(
            probabilities.numpy(),
            labels,
            getattr(val_loader.dataset, "group_ids", None),
            model.class_names,
            review_coverage,
        )
    return model.calibration
