"""Spatial attribution for one classifier input."""

import torch


@torch.enable_grad()
def grad_cam(model, inputs, class_index=None, target_layer=None):
    """Return raw logits and a normalized, native-resolution Grad-CAM grid.

    The caller should put the model in eval mode and serialize concurrent
    forwards on this instance while the temporary hook is active.
    """
    if inputs.ndim != 4 or inputs.shape[0] != 1:
        raise ValueError("Grad-CAM requires a single NCHW input.")
    if isinstance(target_layer, str):
        target_layer = model.get_submodule(target_layer)
    if target_layer is None:
        base = getattr(model, "base_model", model)
        target_layer = getattr(base, "layer4", None)
        if target_layer is None:
            target_layer = getattr(base, "features", None)
        if target_layer is None:
            convolutions = [m for m in base.modules() if isinstance(m, torch.nn.Conv2d)]
            if not convolutions:
                raise ValueError("No spatial layer found for Grad-CAM.")
            target_layer = convolutions[-1]

    features = []
    hook = target_layer.register_forward_hook(lambda module, args, output: features.append(output))
    try:
        logits = model(inputs.detach().requires_grad_(True))
        if not features or features[-1].ndim != 4:
            raise ValueError("Target layer must produce a spatial feature map.")
        activation = features[-1]
        if class_index is None:
            class_index = logits[0].argmax().item()
        gradient = torch.autograd.grad(logits[0, class_index], activation)[0]
    finally:
        hook.remove()

    weights = gradient.mean(dim=(2, 3), keepdim=True)
    cam = (activation.detach() * weights).sum(dim=1)[0].relu().cpu()
    return logits.detach(), cam / cam.max().clamp_min(1e-12)
