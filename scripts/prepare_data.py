"""Prepare image datasets for skin disease classification.

The script normalizes supported dataset layouts into:

    output/
      train/<class_name>/*.jpg
      val/<class_name>/*.jpg
      test/<class_name>/*.jpg
      manifest.csv
      class_to_idx.json

It intentionally uses only the Python standard library so it can run before
the ML dependencies are installed.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple


CLASS_NAMES = [
    "melanoma",
    "melanocytic_nevus",
    "basal_cell_carcinoma",
    "actinic_keratosis",
    "benign_keratosis",
    "dermatofibroma",
    "vascular_lesion",
]

HAM10000_LABEL_MAP = {
    "akiec": "actinic_keratosis",
    "bcc": "basal_cell_carcinoma",
    "bkl": "benign_keratosis",
    "df": "dermatofibroma",
    "mel": "melanoma",
    "nv": "melanocytic_nevus",
    "vasc": "vascular_lesion",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SPLIT_NAMES = ("train", "val", "test")


@dataclass(frozen=True)
class Sample:
    path: Path
    label: str


def parse_split(split_parts: Sequence[str]) -> Dict[str, float]:
    """Parse split tokens such as train:0.7 val:0.15 test:0.15."""
    ratios: Dict[str, float] = {}
    for part in split_parts:
        if ":" not in part:
            raise ValueError(f"Invalid split token '{part}'. Expected name:ratio.")
        name, raw_ratio = part.split(":", 1)
        name = name.strip().lower()
        if name not in SPLIT_NAMES:
            raise ValueError(f"Unknown split '{name}'. Expected one of {SPLIT_NAMES}.")
        ratios[name] = float(raw_ratio)

    missing = [name for name in SPLIT_NAMES if name not in ratios]
    if missing:
        raise ValueError(f"Missing split ratios for: {', '.join(missing)}")

    total = sum(ratios.values())
    if total <= 0:
        raise ValueError("Split ratios must sum to a positive value.")

    return {name: ratio / total for name, ratio in ratios.items()}


def is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def has_images(path: Path) -> bool:
    return path.exists() and any(is_image(child) for child in path.rglob("*"))


def sanitize_label(label: str) -> str:
    label = label.strip().lower().replace(" ", "_").replace("-", "_")
    label = re.sub(r"[^a-z0-9_]+", "", label)
    label = re.sub(r"_+", "_", label).strip("_")
    if not label:
        raise ValueError("Encountered an empty class label.")
    return label


def detect_format(source: Path, explicit_format: str, metadata: Path | None) -> str:
    if explicit_format != "auto":
        return explicit_format

    metadata_candidate = metadata or source / "HAM10000_metadata.csv"
    if source.is_file() and source.suffix.lower() == ".csv":
        return "csv"
    if metadata_candidate.exists():
        with metadata_candidate.open("r", newline="") as handle:
            reader = csv.DictReader(handle)
            fields = set(reader.fieldnames or [])
        if {"image_id", "dx"}.issubset(fields):
            return "ham10000"
        if {"image_path", "label"}.issubset(fields):
            return "csv"

    return "folder"


def collect_folder_samples(source: Path) -> Tuple[List[Sample], List[str]]:
    """Collect samples from class folders or an already split dataset."""
    if not source.exists():
        raise FileNotFoundError(f"Source path does not exist: {source}")

    split_dirs = [source / split for split in SPLIT_NAMES]
    if all(path.exists() for path in split_dirs) and any(has_images(path) for path in split_dirs):
        samples: List[Sample] = []
        labels = set()
        for split_dir in split_dirs:
            for class_dir in sorted(child for child in split_dir.iterdir() if child.is_dir()):
                label = sanitize_label(class_dir.name)
                labels.add(label)
                samples.extend(Sample(path=path, label=label) for path in class_dir.rglob("*") if is_image(path))
        return samples, ordered_labels(labels)

    class_dirs = [child for child in sorted(source.iterdir()) if child.is_dir() and has_images(child)]
    if not class_dirs:
        raise ValueError(
            f"No class folders with images found in {source}. Expected source/<class_name>/*.jpg."
        )

    samples = []
    labels = set()
    for class_dir in class_dirs:
        label = sanitize_label(class_dir.name)
        labels.add(label)
        samples.extend(Sample(path=path, label=label) for path in class_dir.rglob("*") if is_image(path))

    return samples, ordered_labels(labels)


def collect_csv_samples(source: Path, metadata: Path | None) -> Tuple[List[Sample], List[str]]:
    csv_path = metadata or (source if source.is_file() else source / "metadata.csv")
    if not csv_path.exists():
        raise FileNotFoundError(
            f"CSV metadata not found: {csv_path}. Provide --metadata with image_path,label columns."
        )

    base_dir = source.parent if source.is_file() else source
    samples: List[Sample] = []
    labels = set()

    with csv_path.open("r", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"image_path", "label"}
        fields = set(reader.fieldnames or [])
        if not required.issubset(fields):
            raise ValueError(f"{csv_path} must contain columns: image_path,label")

        for row in reader:
            label = sanitize_label(row["label"])
            image_path = Path(row["image_path"])
            if not image_path.is_absolute():
                image_path = base_dir / image_path
            if not is_image(image_path):
                continue
            labels.add(label)
            samples.append(Sample(path=image_path, label=label))

    return samples, ordered_labels(labels)


def index_images(source: Path, image_dir: Path | None) -> Dict[str, Path]:
    search_roots: List[Path]
    if image_dir is not None:
        search_roots = [image_dir]
    else:
        candidates = [
            source / "HAM10000_images",
            source / "HAM10000_images_part_1",
            source / "HAM10000_images_part_2",
            source,
        ]
        search_roots = [path for path in candidates if path.exists()]

    by_stem: Dict[str, Path] = {}
    for root in search_roots:
        for image_path in root.rglob("*"):
            if is_image(image_path):
                by_stem.setdefault(image_path.stem, image_path)
    return by_stem


def collect_ham10000_samples(source: Path, metadata: Path | None, image_dir: Path | None) -> Tuple[List[Sample], List[str]]:
    metadata_path = metadata or source / "HAM10000_metadata.csv"
    if not metadata_path.exists():
        raise FileNotFoundError(f"HAM10000 metadata file not found: {metadata_path}")

    images_by_stem = index_images(source, image_dir)
    if not images_by_stem:
        raise ValueError(f"No image files found under {image_dir or source}")

    samples: List[Sample] = []
    missing_images = 0

    with metadata_path.open("r", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"image_id", "dx"}
        fields = set(reader.fieldnames or [])
        if not required.issubset(fields):
            raise ValueError(f"{metadata_path} must contain columns: image_id,dx")

        for row in reader:
            label = HAM10000_LABEL_MAP.get(row["dx"])
            if label is None:
                continue
            image_path = images_by_stem.get(row["image_id"])
            if image_path is None:
                missing_images += 1
                continue
            samples.append(Sample(path=image_path, label=label))

    if missing_images:
        print(f"Warning: skipped {missing_images} metadata rows without matching image files.", file=sys.stderr)

    return samples, CLASS_NAMES


def ordered_labels(labels: Iterable[str]) -> List[str]:
    label_set = set(labels)
    known = [label for label in CLASS_NAMES if label in label_set]
    custom = sorted(label for label in label_set if label not in CLASS_NAMES)
    return known + custom


def split_counts(n_items: int, ratios: Mapping[str, float]) -> Dict[str, int]:
    raw = {split: ratios[split] * n_items for split in SPLIT_NAMES}
    counts = {split: int(raw[split]) for split in SPLIT_NAMES}
    remainder = n_items - sum(counts.values())

    order = sorted(SPLIT_NAMES, key=lambda split: raw[split] - counts[split], reverse=True)
    for split in order[:remainder]:
        counts[split] += 1

    active_splits = [split for split in SPLIT_NAMES if ratios[split] > 0]
    if n_items >= len(active_splits):
        for split in active_splits:
            if counts[split] == 0:
                donor = max(active_splits, key=lambda candidate: counts[candidate])
                if counts[donor] > 1:
                    counts[donor] -= 1
                    counts[split] += 1

    return counts


def stratified_split(samples: Sequence[Sample], ratios: Mapping[str, float], seed: int) -> Dict[str, List[Sample]]:
    rng = random.Random(seed)
    grouped: Dict[str, List[Sample]] = defaultdict(list)
    for sample in samples:
        grouped[sample.label].append(sample)

    splits = {name: [] for name in SPLIT_NAMES}
    for label, label_samples in grouped.items():
        rng.shuffle(label_samples)
        counts = split_counts(len(label_samples), ratios)
        start = 0
        for split_name in SPLIT_NAMES:
            end = start + counts[split_name]
            splits[split_name].extend(label_samples[start:end])
            start = end

    for split_samples in splits.values():
        rng.shuffle(split_samples)

    return splits


def unique_destination(base_dir: Path, filename: str) -> Path:
    candidate = base_dir / filename
    if not candidate.exists():
        return candidate

    stem = candidate.stem
    suffix = candidate.suffix
    counter = 1
    while True:
        candidate = base_dir / f"{stem}_{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def materialize_dataset(
    splits: Mapping[str, Sequence[Sample]],
    output: Path,
    class_names: Sequence[str],
    operation: str,
    dry_run: bool,
) -> List[Dict[str, str]]:
    manifest_rows: List[Dict[str, str]] = []

    for split_name in SPLIT_NAMES:
        for class_name in class_names:
            target_dir = output / split_name / class_name
            if not dry_run:
                target_dir.mkdir(parents=True, exist_ok=True)

    for split_name, split_samples in splits.items():
        for sample in split_samples:
            target_dir = output / split_name / sample.label
            destination = unique_destination(target_dir, sample.path.name)
            if not dry_run:
                if operation == "copy":
                    shutil.copy2(sample.path, destination)
                elif operation == "move":
                    shutil.move(str(sample.path), str(destination))
                elif operation == "hardlink":
                    try:
                        destination.hardlink_to(sample.path)
                    except OSError:
                        shutil.copy2(sample.path, destination)
                else:
                    raise ValueError(f"Unknown operation: {operation}")

            manifest_rows.append(
                {
                    "split": split_name,
                    "label": sample.label,
                    "source_path": str(sample.path),
                    "dest_path": str(destination),
                }
            )

    if not dry_run:
        with (output / "manifest.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["split", "label", "source_path", "dest_path"])
            writer.writeheader()
            writer.writerows(manifest_rows)

        class_to_idx = {class_name: idx for idx, class_name in enumerate(class_names)}
        with (output / "class_to_idx.json").open("w") as handle:
            json.dump(class_to_idx, handle, indent=2)

    return manifest_rows


def print_summary(rows: Sequence[Mapping[str, str]], class_names: Sequence[str], output: Path, dry_run: bool) -> None:
    counts = Counter((row["split"], row["label"]) for row in rows)
    split_totals = Counter(row["split"] for row in rows)

    print("Prepared dataset summary")
    print(f"Output: {output}{' (dry run)' if dry_run else ''}")
    print(f"Total images: {len(rows)}")

    for split_name in SPLIT_NAMES:
        print(f"\n{split_name}: {split_totals[split_name]}")
        for class_name in class_names:
            value = counts[(split_name, class_name)]
            if value:
                print(f"  {class_name}: {value}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare skin disease image datasets.")
    parser.add_argument("--source", required=True, type=Path, help="Dataset root directory or CSV path.")
    parser.add_argument("--output", type=Path, default=Path("data/processed"), help="Prepared dataset output directory.")
    parser.add_argument(
        "--format",
        choices=("auto", "folder", "csv", "ham10000"),
        default="auto",
        help="Input dataset format.",
    )
    parser.add_argument("--metadata", type=Path, default=None, help="CSV metadata path for csv or HAM10000 format.")
    parser.add_argument("--image-dir", type=Path, default=None, help="Image directory override for HAM10000 format.")
    parser.add_argument(
        "--split",
        nargs="+",
        default=["train:0.70", "val:0.15", "test:0.15"],
        help="Split ratios, e.g. --split train:0.7 val:0.15 test:0.15",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for stratified splitting.")
    parser.add_argument(
        "--operation",
        choices=("copy", "move", "hardlink"),
        default="copy",
        help="How to materialize images into the output directory.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Delete the output directory before writing.")
    parser.add_argument("--dry-run", action="store_true", help="Report planned output without writing files.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        ratios = parse_split(args.split)
        dataset_format = detect_format(args.source, args.format, args.metadata)

        if dataset_format == "folder":
            samples, class_names = collect_folder_samples(args.source)
        elif dataset_format == "csv":
            samples, class_names = collect_csv_samples(args.source, args.metadata)
        elif dataset_format == "ham10000":
            samples, class_names = collect_ham10000_samples(args.source, args.metadata, args.image_dir)
        else:
            raise ValueError(f"Unsupported format: {dataset_format}")

        if not samples:
            raise ValueError(f"No image samples found in {args.source}.")

        if args.output.exists() and any(args.output.iterdir()) and args.overwrite and not args.dry_run:
            shutil.rmtree(args.output)
        elif args.output.exists() and any(args.output.iterdir()) and not args.overwrite and not args.dry_run:
            raise FileExistsError(
                f"Output directory is not empty: {args.output}. Use --overwrite or choose another --output."
            )

        splits = stratified_split(samples, ratios, args.seed)
        rows = materialize_dataset(splits, args.output, class_names, args.operation, args.dry_run)
        print_summary(rows, class_names, args.output, args.dry_run)
        return 0

    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
