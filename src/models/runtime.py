"""Shared model construction and preprocessing settings for all entry points."""

import torch

from ..data.dataset import SkinDiseaseDataset
from ..data.transforms import IMAGENET_MEAN, IMAGENET_STD
from .custom_cnn import get_custom_model
from .transfer_learning import MODEL_REGISTRY, get_transfer_model


def resolve_device(device="auto"):
    if device in (None, "auto"):
        if torch.cuda.is_available():
            return "cuda"
        return "mps" if torch.backends.mps.is_available() else "cpu"
    if (device == "cuda" and not torch.cuda.is_available()) or (
        device == "mps" and not torch.backends.mps.is_available()
    ):
        return "cpu"
    return device


def build_model(architecture, num_classes, *, pretrained=False, dropout=0.5):
    architecture = architecture.lower()
    if architecture in MODEL_REGISTRY:
        model = get_transfer_model(
            architecture, num_classes=num_classes, pretrained=pretrained, dropout=dropout
        )
    else:
        model = get_custom_model(architecture, num_classes=num_classes, dropout=dropout)
    model.architecture = architecture
    return model


def load_checkpoint(path, device="auto", config=None):
    """Prefer the saved label order and preprocessing over external defaults."""
    config = config or {}
    data = config.get("data", {})
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    architecture = checkpoint.get("architecture") or config.get("model", {}).get(
        "architecture", "resnet50"
    )
    classes = (
        checkpoint.get("class_names")
        or data.get("classes")
        or SkinDiseaseDataset.DEFAULT_CLASS_NAMES
    )
    count = checkpoint.get("num_classes") or data.get("num_classes", len(classes))
    if count != len(classes) or len(set(classes)) != count:
        raise ValueError("Checkpoint class count and label names disagree.")
    model = build_model(architecture, count)
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
    model.class_names = list(classes)
    model.image_size = tuple(checkpoint.get("image_size") or data.get("image_size", (224, 224)))
    model.mean = checkpoint.get("mean") or data.get("mean", IMAGENET_MEAN)
    model.std = checkpoint.get("std") or data.get("std", IMAGENET_STD)
    model.temperature = float(checkpoint.get("temperature", 1.0))
    model.tta = checkpoint.get("tta", False)
    if not isinstance(model.tta, bool):
        raise ValueError("Checkpoint tta must be a boolean.")
    model.calibration = checkpoint.get("calibration")
    model.seed = checkpoint.get("seed")
    if model.seed is None:
        model.seed = config.get("project", {}).get("seed", 42)
    model.evaluation = checkpoint.get("evaluation")
    model.epoch = checkpoint.get("epoch")
    model.initial_epoch = checkpoint.get("initial_epoch") or 0
    model.val_f1_macro = checkpoint.get("val_f1_macro")
    if not 0 < model.temperature < float("inf"):
        raise ValueError("Invalid temperature in checkpoint.")
    return model.to(resolve_device(device)).eval()
