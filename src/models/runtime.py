"""Shared model construction and preprocessing settings for all entry points."""

import os
from pathlib import Path

import torch

from ..data.dataset import SkinDiseaseDataset
from ..data.transforms import IMAGENET_MEAN, IMAGENET_STD
from .custom_cnn import get_custom_model
from .ensemble import EnsembleModel
from .review import validate_policy
from .transfer_learning import MODEL_REGISTRY, get_transfer_model


def default_checkpoint():
    """Respect an explicit environment path, including one that is currently missing."""
    if os.getenv("MODEL_PATH"):
        return os.environ["MODEL_PATH"]
    root = Path("models/checkpoints")
    for name in ("balanced.pth", "study.pth", "review.pth", "calibrated.pth"):
        if (root / name).is_file():
            return str(root / name)
    return str(root / "best_model.pth")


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


def model_summary(model):
    """Common architecture metadata and aggregate evaluation for the API and UI."""
    return {
        "architecture": model.architecture,
        "members": getattr(model, "members", None),
        "num_classes": model.num_classes,
        "classes": model.class_names,
        "image_size": model.image_size,
        "parameters": model.get_num_parameters(),
        "temperature": model.temperature,
        "tta": model.tta,
        "calibration": model.calibration,
        "review_policy": model.review_policy,
        "evaluation": model.evaluation,
        "epoch": model.initial_epoch + model.epoch + 1 if model.epoch is not None else None,
        "val_f1_macro": model.val_f1_macro,
    }


def check_compatible(first, second):
    """Inputs and output coordinates must match before combining or comparing logits."""
    for field in ("class_names", "image_size", "mean", "std"):
        if tuple(getattr(first, field)) != tuple(getattr(second, field)):
            raise ValueError(f"Both checkpoints must use the same {field}.")


def blend_checkpoints(first, second, *, tta=False):
    """Build a two-model arithmetic mean for fresh validation calibration."""
    check_compatible(first, second)
    if any(
        getattr(member, "members", None) or isinstance(member, EnsembleModel)
        for member in (first, second)
    ):
        raise ValueError("Use two individual checkpoints for a blend.")
    if first.tta != second.tta and not tta:
        raise ValueError("View settings differ. Use --tta to enable four views for both.")
    model = EnsembleModel([first, second], strategy="mean_logits")
    model.architecture = "ensemble"
    model.members = [
        {"architecture": m.architecture, "epoch": model_summary(m)["epoch"]}
        for m in (first, second)
    ]
    for field in ("class_names", "image_size", "mean", "std", "seed"):
        setattr(model, field, getattr(first, field))
    model.temperature = 1.0
    model.tta = tta or first.tta
    model.calibration = model.evaluation = model.review_policy = None
    model.epoch = model.val_f1_macro = None
    model.initial_epoch = 0
    return model.eval()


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
    if architecture == "balanced_fusion":
        from .balanced import BalancedFusion

        members = checkpoint.get("members")
        if (
            count != 7 or not isinstance(members, list) or len(members) != 3
            or not all(isinstance(m, dict) and isinstance(m.get("architecture"), str) for m in members)
            or not checkpoint.get("tta")
        ):
            raise ValueError("Expected a seven-class, four-view fusion checkpoint.")
        model = BalancedFusion([build_model(m["architecture"], count) for m in members[:2]])
        model.members = members
    elif architecture == "ensemble":
        members = checkpoint.get("members")
        if (
            not isinstance(members, list)
            or len(members) != 2
            or not all(
                isinstance(m, dict)
                and isinstance(m.get("architecture"), str)
                and m["architecture"] != "ensemble"
                for m in members
            )
        ):
            raise ValueError("Expected two individual ensemble members.")
        model = EnsembleModel(
            [build_model(m["architecture"], count) for m in members], strategy="mean_logits"
        )
        model.architecture = architecture
        model.members = members
    else:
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
    model.review_policy = checkpoint.get("review_policy")
    validate_policy(model.review_policy, model.class_names)
    model.seed = checkpoint.get("seed")
    if model.seed is None:
        model.seed = config.get("project", {}).get("seed", 42)
    model.evaluation = checkpoint.get("evaluation")
    model.epoch = checkpoint.get("epoch")
    model.initial_epoch = checkpoint.get("initial_epoch") or 0
    model.val_f1_macro = checkpoint.get("val_f1_macro")
    if not 0 < model.temperature < float("inf"):
        raise ValueError("Invalid temperature in checkpoint.")
    if architecture == "balanced_fusion" and resolve_device(device) in ("cuda", "mps"):
        model.models[2].half()
    return model.to(resolve_device(device)).eval()
