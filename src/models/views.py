"""Shared orientation ensemble for validation, scoring, attribution and export."""

import torch
from torch import nn

# Each transform is its own inverse. Keep the original image first.
FLIPS = ((), (-1,), (-2,), (-2, -1))
DEFAULT_THRESHOLD = 0.5


def view_logits(model, inputs):
    """Return V × N × C logits, preserving image order within each view."""
    if not getattr(model, "tta", False):
        return model(inputs).unsqueeze(0)
    batch = torch.cat([inputs] + [inputs.flip(dims) for dims in FLIPS[1:]])
    return model(batch).unflatten(0, (len(FLIPS), -1))


def score_views(views, temperature, threshold=DEFAULT_THRESHOLD):
    """Score the ensemble and flag low scores or inconsistent top classes."""
    probabilities = (views.mean(0) / temperature).softmax(dim=1).cpu()
    if not torch.isfinite(probabilities).all():
        raise ValueError("The model produced non-finite scores.")
    votes = views.argmax(dim=-1).T.cpu()
    low = probabilities.amax(dim=1) < threshold
    disagreement = (votes != votes[:, :1]).any(dim=1)
    return probabilities, votes, low, disagreement


def align_maps(maps):
    """Undo each reflection before combining V × H × W attribution grids."""
    if len(maps) == 1:
        return maps[0]
    return torch.stack([grid.flip(dims) for grid, dims in zip(maps, FLIPS, strict=True)]).mean(0)


class EnsembleLogits(nn.Module):
    """Include view aggregation in a portable raw-logit model."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, inputs):
        return view_logits(self.model, inputs).mean(0)
