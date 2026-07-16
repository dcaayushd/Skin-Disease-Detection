"""Post-hoc temperature scaling. Call only with the validation split."""

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from sklearn.metrics import f1_score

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
def calibrate(model, val_loader, device):
    model.eval()
    logits, targets = [], []
    for images, labels in val_loader:
        logits.append(view_logits(model, images.to(device)).cpu())
        targets.append(labels)
    views = torch.cat(logits, dim=1).numpy()
    labels = torch.cat(targets).numpy()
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
    return model.calibration
