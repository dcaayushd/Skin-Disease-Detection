"""Spatial attribution for one classifier input."""

import torch
from torch.nn import functional as F

from .views import align_maps, view_logits


def _spatial_layer(model):
    base = getattr(model, "base_model", model)
    for name in ("layer4", "features"):
        layer = getattr(base, name, None)
        if layer is not None:
            return layer
    convolutions = [m for m in base.modules() if isinstance(m, torch.nn.Conv2d)]
    if not convolutions:
        raise ValueError("No spatial layer found for Grad-CAM.")
    return convolutions[-1]


def _combine_features(features, gradients):
    """Sum signed contributions before rectification, including all blend members."""
    size = tuple(max(a.shape[i] for a in features) for i in (2, 3))
    contributions = []
    for activation, gradient in zip(features, gradients, strict=True):
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        cam = (activation.detach() * weights).sum(dim=1, keepdim=True)
        if cam.shape[-2:] != size:
            cam = F.interpolate(cam, size=size, mode="bilinear", align_corners=False)
        contributions.append(cam.squeeze(1))
    return torch.stack(contributions).sum(0).relu()


def _patch_grid(tensor):
    patches = tensor[:, 1:].transpose(1, 2).float()
    side = int(patches.shape[-1] ** 0.5)
    return patches.unflatten(-1, (side, side))


@torch.enable_grad()
def explain_views(
    model, inputs, class_index=None, target_layer=None, *, all_classes=False
):
    """Return per-view logits and an aligned, normalized Grad-CAM grid.

    The caller should put the model in eval mode and serialize concurrent
    forwards on this instance while the temporary hook is active.
    """
    if inputs.ndim != 4 or inputs.shape[0] != 1:
        raise ValueError("Grad-CAM requires a single NCHW input.")
    if isinstance(target_layer, str):
        target_layer = model.get_submodule(target_layer)
    # The transformer can choose different numerical kernels during backpropagation.
    # Always report the same scores as the normal prediction path.
    scored = None
    tokens = False
    if getattr(model, "architecture", None) == "balanced_fusion":
        with torch.inference_mode():
            scored = view_logits(model, inputs)
    if target_layer is not None:
        layers = [target_layer]
    elif getattr(model, "architecture", None) == "balanced_fusion":
        layers = [_spatial_layer(member) for member in model.models[:2]]
        # Include the final attention step so both CLS and mean-patch predictions
        # contribute gradients to the spatial patch tokens.
        layers.append(model.models[2].blocks[-2])
        tokens = True
    elif getattr(model, "strategy", None) == "mean_logits":
        layers = [_spatial_layer(member) for member in model.models]
    else:
        layers = [_spatial_layer(model)]

    captured, hooks = {}, []

    def capture(module, args, output):
        captured[module] = output

    try:
        for layer in layers:
            hooks.append(layer.register_forward_hook(capture))
        views = view_logits(model, inputs.detach().requires_grad_(True))
        features = [captured[layer] for layer in layers if layer in captured]
        logits = views.mean(0)
        if len(features) != len(layers) or any(
            a.ndim != 4 for a in (features[:-1] if tokens else features)
        ):
            raise ValueError("Target layer must produce a spatial feature map.")
        if all_classes:
            targets = range(logits.shape[1])
        else:
            ranking = scored.mean(0) if scored is not None else logits
            targets = [
                ranking[0].argmax().item() if class_index is None else class_index
            ]
        maps = []
        # Reuse one forward pass and release its graph on the final class.
        for i, target in enumerate(targets):
            gradients = torch.autograd.grad(
                logits[0, target], features, retain_graph=i + 1 < len(targets)
            )
            if tokens:
                maps.append(
                    _combine_features(
                        [*features[:-1], _patch_grid(features[-1].detach())],
                        [*gradients[:-1], _patch_grid(gradients[-1])],
                    )
                )
            else:
                maps.append(_combine_features(features, gradients))
    finally:
        for hook in hooks:
            hook.remove()

    grids = torch.stack([align_maps(grid) for grid in torch.stack(maps).cpu()])
    normalized = grids / grids.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
    scores = views.detach() if scored is None else scored
    return scores, normalized if all_classes else normalized[0]


def grad_cam(model, inputs, class_index=None, target_layer=None):
    """Return aggregate raw logits and the map for the same prediction."""
    views, grid = explain_views(model, inputs, class_index, target_layer)
    return views.mean(0), grid
