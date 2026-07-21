"""Fit, evaluate or run the optional HAM10000 image/context classifier."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from scipy.special import softmax
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.loader import create_data_loaders, split_signature
from src.data.transforms import get_val_transforms
from src.evaluation.metrics import MetricsCalculator, grouped_intervals
from src.labels import CLASS_NAMES
from src.models.fusion import (
    apply_head,
    combine,
    context,
    fit_context,
    fit_probes,
    probe_logits,
    normalize_blocks,
    read_context,
    select_blend,
    SITES,
)
from src.models.base import atomic_save
from src.models.runtime import load_checkpoint, resolve_device
from src.models.views import view_logits

ENCODER = "vit_base_patch14_dinov2.lvd142m"


def digest(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def load_models(args):
    import timm

    study = load_checkpoint(args.model, args.device)
    if (
        study.class_names != CLASS_NAMES
        or study.architecture != "ensemble"
        or not study.tta
        or study.image_size != (224, 224)
    ):
        raise ValueError("Expected the seven-class four-view study checkpoint.")
    for net in study.models:
        net.tta = True
    weights = args.output / "dino.pth"
    encoder = timm.create_model(
        ENCODER, pretrained=not weights.exists(), num_classes=0, img_size=280
    )
    if weights.exists():
        encoder.load_state_dict(
            torch.load(weights, map_location="cpu", weights_only=True)
        )
    else:
        torch.save(encoder.state_dict(), weights)
    if args.device != "cpu":
        encoder.half()
    return study, encoder.eval().to(args.device)


@torch.inference_mode()
def features(study, encoder, x, training=False):
    base = None
    if not training:
        base = (
            torch.stack([view_logits(net, x).mean(0) for net in study.models], 1)
            .cpu()
            .numpy()
        )
    resized = torch.nn.functional.interpolate(
        x, 280, mode="bicubic", align_corners=False
    )
    z = encoder.forward_features(
        resized.to(dtype=next(encoder.parameters()).dtype)
    ).float()
    blocks = torch.stack([z[:, 0], z[:, 1:].mean(1)], 1).cpu().numpy()
    return normalize_blocks(blocks), base


def extract(models, loader, device, training=False):
    vectors, scores = [], []
    for x, _ in tqdm(loader):
        v, b = features(*models, x.to(device), training)
        vectors.append(v)
        if b is not None:
            scores.append(b)
    dataset = loader.dataset
    return dict(
        x=np.concatenate(vectors),
        base=None if training else np.concatenate(scores),
        ids=[p.stem for p, _ in dataset.samples],
        y=np.array([y for _, y in dataset.samples]),
        groups=dataset.group_ids,
    )


def stack(data, heads, metadata=None):
    parts = [data["base"], probe_logits(data["x"], heads["image"])[:, None]]
    if metadata is not None:
        parts.append(apply_head(metadata, heads["context"])[:, None])
    return np.concatenate(parts, axis=1)


def report(data, logits, baseline):
    calc = MetricsCalculator()
    y = data["y"]
    pred = logits.argmax(1)
    p = softmax(logits, axis=1)
    return dict(
        samples=len(y),
        correct=int((pred == y).sum()),
        metrics=calc.calculate(y, pred, p),
        per_class=calc.calculate_per_class(y, pred, p),
        confusion_matrix=calc.get_confusion_matrix(y, pred).tolist(),
        lesions=calc.pool_lesions(y, p, data["groups"]),
        intervals=grouped_intervals(
            y, pred, data["groups"], CLASS_NAMES, baseline=baseline.argmax(1)
        ),
    )


def fit(train, val, metadata, temperature):
    heads = {"image": fit_probes(train["x"], train["y"])}
    if metadata:
        heads["context"] = fit_context(read_context(metadata, train["ids"]), train["y"])
    recipes = {}
    baseline = val["base"].mean(1) / temperature
    for name in heads:
        extra = read_context(metadata, val["ids"]) if name == "context" else None
        scores = stack(val, heads, extra)
        recipe = select_blend(scores, val["y"], baseline)
        if recipe is not None:
            recipes[name] = recipe
        else:
            print(f"No qualifying {name} blend. This mode will be unavailable.")
    return dict(heads=heads, recipes=recipes)


def evaluate(data, artifact, metadata, temperature):
    baseline = data["base"].mean(1) / temperature
    results = {"baseline": report(data, baseline, baseline)}
    for name, recipe in artifact["recipes"].items():
        extra = read_context(metadata, data["ids"]) if name == "context" else None
        logits = combine(stack(data, artifact["heads"], extra), recipe)
        results[name] = report(data, logits, baseline)
    for name, row in results.items():
        print(
            name,
            row["correct"],
            "/",
            row["samples"],
            row["metrics"]["accuracy"],
            "macro F1",
            row["metrics"]["f1_macro"],
            "melanoma recall",
            row["per_class"]["melanoma"]["recall"],
        )
    return results


def predict(args, models, artifact):
    study, encoder = models
    transform = get_val_transforms(study.image_size, study.mean, study.std)
    extra = None
    name = "image"
    if any(value is not None for value in (args.age, args.sex, args.site)):
        name = "context"
        extra = np.array(
            [context(args.age, args.sex or "unknown", args.site or "unknown")]
        )
    if name not in artifact["recipes"]:
        raise ValueError(f"No selected {name} model in this artifact.")
    views = []
    for photo in args.photo:
        with Image.open(photo) as image:
            x = transform(ImageOps.exif_transpose(image).convert("RGB")).unsqueeze(0)
        v, b = features(study, encoder, x.to(args.device))
        scores = stack(dict(x=v, base=b), artifact["heads"], extra)
        views.append(softmax(combine(scores, artifact["recipes"][name]), axis=1)[0])
    probabilities = np.mean(views, axis=0)
    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite probabilities.")
    print(
        json.dumps(
            dict(
                mode=name,
                photos=len(views),
                prediction=CLASS_NAMES[probabilities.argmax()],
                scores=dict(zip(CLASS_NAMES, probabilities.tolist())),
            ),
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fit", "evaluate", "predict"])
    parser.add_argument("--output", type=Path, default=Path("output/accuracy"))
    parser.add_argument("--model", default="models/checkpoints/study.pth")
    parser.add_argument("--data", default="data/grouped")
    parser.add_argument("--metadata", type=Path)
    parser.add_argument(
        "--photo", type=Path, nargs="+", help="One or more photos of the same lesion"
    )
    parser.add_argument("--age", type=float)
    parser.add_argument("--sex", choices=["male", "female", "unknown"])
    parser.add_argument("--site", choices=SITES)
    parser.add_argument(
        "--device", choices=["auto", "cpu", "cuda", "mps"], default="auto"
    )
    args = parser.parse_args()
    args.device = resolve_device(args.device)
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "fusion.pth"
    if args.action == "predict" and not args.photo:
        parser.error("predict requires --photo")
    if args.action != "fit":
        artifact = torch.load(path, map_location="cpu", weights_only=True)
        if (
            args.action == "evaluate"
            and "context" in artifact["recipes"]
            and not args.metadata
        ):
            parser.error("Provide --metadata to evaluate the fitted context model.")
    models = load_models(args)
    study = models[0]
    hashes = [digest(args.model), digest(args.output / "dino.pth")]
    if args.action != "fit" and hashes != artifact["weights"]:
        raise ValueError("Weights changed since fitting.")
    if args.action == "predict":
        return predict(args, models, artifact)
    train, val, test = create_data_loaders(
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
    if any(
        not getattr(loader.dataset, "group_ids", None) for loader in (train, val, test)
    ):
        raise ValueError("A lesion-disjoint manifest is required.")
    signature = split_signature(train.dataset, val.dataset)
    if args.action == "fit":
        train.dataset.transform = val.dataset.transform
        data = extract(models, val, args.device)
        artifact = fit(
            extract(models, train, args.device, True),
            data,
            args.metadata,
            study.temperature,
        )
        artifact.update(
            weights=hashes,
            signature=signature,
            manifest=digest(Path(args.data) / "manifest.csv"),
            metadata=digest(args.metadata) if args.metadata else None,
        )
        atomic_save(artifact, path)
        split = "validation"
    else:
        if "context" in artifact["recipes"] and artifact["metadata"] != digest(
            args.metadata
        ):
            raise ValueError("Context data changed since fitting.")
        if artifact["signature"] != signature or artifact["manifest"] != digest(
            Path(args.data) / "manifest.csv"
        ):
            raise ValueError("Dataset assignments changed since fitting.")
        data = extract(models, test, args.device)
        split = "test"
    results = evaluate(data, artifact, args.metadata, study.temperature)
    (args.output / f"{split}.json").write_text(
        json.dumps(results, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
