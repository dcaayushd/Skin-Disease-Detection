"""Four-view image fusion with a validation-selected class balance."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .base import BaseModel
from .fusion import _probe, combine, fit_blend
from ..evaluation.calibration import fit_temperature

ENCODER = "vit_base_patch14_dinov2.lvd142m"


class BalancedFusion(BaseModel):
    architecture = "balanced_fusion"

    def __init__(self, resnets, encoder=None):
        super().__init__(7, 0)
        if encoder is None:
            import timm

            encoder = timm.create_model(
                ENCODER, pretrained=False, num_classes=0, img_size=280
            )
        self.models = nn.ModuleList([*resnets, encoder])
        self.probes = nn.ModuleList([_probe(1536) for _ in range(4)])
        self.register_buffer("scales", torch.ones(3))
        self.register_buffer("offsets", torch.zeros(7))

    def components(self, x):
        first, second, encoder = self.models
        resized = F.interpolate(x, 280, mode="bicubic", align_corners=False)
        tokens = encoder.forward_features(
            resized.to(next(encoder.parameters()).dtype)
        ).float()
        features = torch.cat(
            [F.normalize(tokens[:, 0]), F.normalize(tokens[:, 1:].mean(1))], 1
        )
        logits = torch.stack([probe(features) for probe in self.probes]).mean(0)
        return torch.stack([first(x), second(x), logits], 1)

    def forward(self, x):
        return (self.components(x) * self.scales[None, :, None]).sum(1) + self.offsets


def measures(y, logits):
    if logits.shape != (len(y), 7) or not np.isfinite(logits).all():
        raise ValueError("Expected seven finite scores per validation photo.")
    predictions = logits.argmax(1)
    counts = np.bincount(y * 7 + predictions, minlength=49).reshape(7, 7)
    support = counts.sum(1)
    if not support.all():
        raise ValueError("Validation requires every class.")
    recall = counts.diagonal() / support
    f1 = 2 * counts.diagonal() / (support + counts.sum(0))
    return counts.trace() / len(y), recall, f1.mean()


def balance(scores, y):
    """Select blend weights and bounded offsets on validation images only."""
    baseline = scores[:, :2].mean(1)
    accuracy, recall, f1 = measures(y, baseline)
    recipe = fit_blend(scores, y)
    original = np.array([0.5, 0.5, 0]) / fit_temperature(baseline, y)["temperature"]
    # Interpolate with the calibrated ResNet blend. Explore bounded class shifts
    # in coarse steps, penalizing large adjustments to reduce overfitting.
    best = None
    for weight in (0, 0.25, 0.5, 0.75, 1):
        scales = original * (1 - weight) + weight * np.array(recipe["scales"])
        offsets = weight * np.array(recipe["offsets"])
        raw = combine(scores, dict(scales=scales, offsets=offsets))

        def quality(delta):
            acc, r, macro = measures(y, raw + delta)
            loss = (
                max(accuracy - 0.01 - acc, 0)
                + max(f1 - macro, 0)
                + max(recall.min() - r.min(), 0)
            )
            return (
                r.mean()
                + macro
                + 0.35 * r.min()
                + 0.25 * acc
                - 4 * loss
                - 0.002 * (delta @ delta)
            )

        for initial in (0.0, 0.5, 1.0):
            shift = initial * (recall < 0.75)
            for _ in range(3):
                for i in np.argsort(recall):
                    options = [shift.copy()]
                    for value in np.arange(-1.25, 1.51, 0.25):
                        option = shift.copy()
                        option[i] = value
                        options.append(option)
                    shift = max(options, key=quality)
                acc, r, macro = measures(y, raw + shift)
                if acc < accuracy - 0.01 or macro < f1 or r.min() < recall.min():
                    continue
                score = quality(shift)
                if best is None or score > best[0]:
                    best = (
                        score,
                        dict(
                            scales=scales.tolist(), offsets=(offsets + shift).tolist()
                        ),
                    )
    if best is None:
        raise ValueError(
            "No validation setting met the accuracy and class performance floors."
        )
    return best[1]
