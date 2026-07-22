"""Prepare a four-view, class-balanced image checkpoint from the fitted fusion heads."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.fusion import digest, load_models
from src.data.loader import create_data_loaders, split_signature
from src.models.balanced import BalancedFusion, balance, measures
from src.models.base import atomic_save
from src.models.runtime import resolve_device
from src.models.views import FLIPS
from src.evaluation.calibration import calibrate_views


@torch.inference_mode()
def validation_components(model, loader, device):
    chunks = []
    for x, _ in tqdm(loader):
        x = x.to(device)
        chunks.append(
            torch.stack(
                [model.components(x.flip(dims) if dims else x) for dims in FLIPS]
            ).cpu()
        )
    return torch.cat(chunks, dim=1).numpy()


def main(args):
    torch.set_num_threads(4)
    args.device = resolve_device(args.device)
    artifact = torch.load(
        args.output / "fusion.pth", map_location="cpu", weights_only=True
    )
    if artifact["weights"] != [digest(args.model), digest(args.output / "dino.pth")]:
        raise ValueError("Expected original fusion weights.")
    study, encoder = load_models(args)
    train, val, _ = create_data_loaders(
        args.data,
        16,
        study.image_size,
        0,
        class_names=study.class_names,
        mean=study.mean,
        std=study.std,
        seed=study.seed,
        shuffle=False,
    )
    signature = split_signature(train.dataset, val.dataset)
    manifest = digest(Path(args.data) / "manifest.csv")
    if artifact["signature"] != signature or artifact["manifest"] != manifest:
        raise ValueError("Dataset assignments changed since training.")
    model = BalancedFusion(study.models, encoder)
    for probe, state in zip(model.probes, artifact["heads"]["image"], strict=True):
        probe.load_state_dict(state)
    model.to(args.device).eval()
    model.members = study.members + [dict(architecture="DINOv2 ViT-B/14")]
    fields = ("class_names", "image_size", "mean", "std", "seed", "tta")
    for field in fields:
        setattr(model, field, getattr(study, field))
    views = validation_components(model, val, args.device)
    labels = np.array([y for _, y in val.dataset.samples])
    recipe = balance(views.mean(0), labels)
    model.scales.copy_(torch.tensor(recipe["scales"]))
    model.offsets.copy_(torch.tensor(recipe["offsets"]))
    logits = (
        views * np.array(recipe["scales"], dtype=np.float32)[None, None, :, None]
    ).sum(2) + np.array(recipe["offsets"], dtype=np.float32)
    print("Validation accuracy, recalls and macro F1", measures(labels, logits.mean(0)))
    calibrate_views(model, val, logits, labels, review_coverage=0.95)
    keys = fields + (
        "architecture",
        "members",
        "temperature",
        "calibration",
        "review_policy",
    )
    atomic_save(
        dict(
            model_state_dict=model.cpu().state_dict(),
            **{k: getattr(model, k) for k in keys},
        ),
        args.output / "balanced-val.pth",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/grouped")
    parser.add_argument("--model", default="models/checkpoints/study.pth")
    parser.add_argument("--output", type=Path, default=Path("output/accuracy"))
    parser.add_argument("--device", default="auto")
    main(parser.parse_args())
