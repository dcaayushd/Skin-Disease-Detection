"""Check a prepared dataset for group leakage and byte-identical images."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


def audit(root: Path, metadata: Path | None = None) -> dict:
    """Audit an existing manifest without changing the files or loading PyTorch."""
    reference = {}
    if metadata:
        with metadata.open(newline="") as handle:
            reference = {r["image_id"]: r["lesion_id"] for r in csv.DictReader(handle)}

    with (root / "manifest.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("Empty dataset manifest.")

    splits = ("train", "val", "test")
    groups = defaultdict(set)
    labels = {}
    counts = {split: Counter() for split in splits}
    labels_by_split = {split: Counter() for split in splits}
    sizes = defaultdict(list)
    seen = set()
    for row in rows:
        split, label = row["split"], row["label"]
        if split not in counts or Path(label).name != label or label in ("", ".", ".."):
            raise ValueError("Invalid split or label in manifest.")
        path = root / split / label / Path(row["dest_path"]).name
        if path in seen:
            raise ValueError(f"Duplicate manifest entry for {path}.")
        seen.add(path)
        sizes[path.stat().st_size].append((path, split))
        labels_by_split[split][label] += 1
        group = row.get("group_id")
        if metadata:
            source_id = Path(row["source_path"]).stem
            expected = reference.get(source_id)
            if not expected or (group and group != expected):
                raise ValueError(f"Missing or conflicting reference group for {source_id}.")
            group = expected
        if group:
            groups[group].add(split)
            counts[split][group] += 1
            if labels.setdefault(group, label) != label:
                raise ValueError(f"Conflicting class labels in group {group}.")

    # Byte-identical files have the same length. Only read files sharing a size.
    duplicates = shared = 0
    for same_size in sizes.values():
        if len(same_size) == 1:
            continue
        hashes = defaultdict(set)
        for path, partition in same_size:
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            hashes[digest.digest()].add(partition)
        duplicates += len(same_size) - len(hashes)
        shared += sum(len(partitions) > 1 for partitions in hashes.values())

    return {
        "images": len(rows),
        "groups": len(groups),
        "images_without_group": len(rows) - sum(sum(c.values()) for c in counts.values()),
        "groups_in_multiple_splits": sum(len(s) > 1 for s in groups.values()),
        "duplicate_copies": duplicates,
        "identical_images_in_multiple_splits": shared,
        "splits": {
            split: {
                "images": sum(labels_by_split[split].values()),
                "groups": len(counts[split]),
                "multi_image_groups": sum(n > 1 for n in counts[split].values()),
                "class_counts": dict(sorted(labels_by_split[split].items())),
            }
            for split in splits
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("data/grouped"))
    parser.add_argument("--metadata", type=Path, help="Verify or recover HAM10000 lesion IDs.")
    parser.add_argument(
        "--require-groups", action="store_true", help="Fail when any group ID is missing."
    )
    args = parser.parse_args()
    try:
        report = audit(args.root, args.metadata)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))
    failed = (
        report["groups_in_multiple_splits"]
        or report["identical_images_in_multiple_splits"]
        or (args.require_groups and report["images_without_group"])
    )
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
