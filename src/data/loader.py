"""DataLoader Utilities"""

import csv
import hashlib
import json
import os
import random
import stat
import sys
from collections import defaultdict
from typing import Optional, Tuple, List, Sequence, Dict
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Sampler, WeightedRandomSampler
import numpy as np

from ..labels import SPLIT_NAMES
from .dataset import SkinDiseaseDataset
from .transforms import IMAGENET_MEAN, IMAGENET_STD, get_transforms


def _init_worker(_worker_id: int) -> None:
    """Keep worker shutdown pipes out of the macOS torch_shm_manager process."""
    if sys.platform != "darwin":
        return
    # Spawn passes the resource tracker and worker sentinel pipes to the child.
    # Keep them open in this worker, but close on exec so joining workers does
    # not wait for the shared-memory manager to exit (5 seconds per worker).
    try:
        descriptors = os.listdir("/dev/fd")
    except OSError:
        from multiprocessing import resource_tracker

        descriptors = [str(resource_tracker.getfd())]
    for name in descriptors:
        if not name.isdecimal() or int(name) <= 2:
            continue
        fd = int(name)
        try:
            if os.get_inheritable(fd) and stat.S_ISFIFO(os.fstat(fd).st_mode):
                os.set_inheritable(fd, False)
        except OSError:
            # The directory descriptor itself may already have closed.
            continue


class LesionSampler(Sampler[int]):
    """One photo per lesion each epoch, rotating without replacement within a lesion."""

    def __init__(self, dataset, seed=42, shuffle=True):
        groups = getattr(dataset, "group_ids", None)
        if groups is None or len(groups) != len(dataset.samples) or not all(groups):
            raise ValueError("Lesion sampling requires a complete grouped manifest.")
        members = defaultdict(list)
        labels = {}
        for index, (group, (_, label)) in enumerate(zip(groups, dataset.samples)):
            if labels.setdefault(group, label) != label:
                raise ValueError(f"Inconsistent class labels within lesion {group}.")
            members[group].append(index)
        self.labels = list(labels.values())
        self.members = list(members.values())
        self.seed = seed
        self.epoch = 0
        self.shuffle = shuffle
        if shuffle:
            rng = random.Random(seed)
            for photos in self.members:
                rng.shuffle(photos)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.members)

    def __iter__(self):
        indices = [photos[self.epoch % len(photos)] for photos in self.members]
        if self.shuffle:
            random.Random(self.seed + self.epoch).shuffle(indices)
        return iter(indices)


def split_signature(train_dataset, val_dataset):
    """Identify ordered training and validation assignments independently of their root.

    Two splits can have the same size and class counts but include different
    images. Record paths relative to each dataset, labels and group membership.
    The separate data audit checks the contents of the files.
    """
    digest = hashlib.sha256()
    for split, dataset in (("train", train_dataset), ("val", val_dataset)):
        groups = getattr(dataset, "group_ids", None)
        for i, (path, label) in enumerate(dataset.samples):
            key = path.relative_to(dataset.root).as_posix()
            row = (split, key, int(label), groups[i] if groups is not None else None)
            digest.update(json.dumps(row, separators=(",", ":")).encode() + b"\n")
    return digest.hexdigest()


def create_data_loaders(
    data_dir: str,
    batch_size: int = 32,
    image_size: Tuple[int, int] = (224, 224),
    num_workers: int = 4,
    val_split: float = 0.15,
    test_split: float = 0.15,
    augmentation_config: Optional[dict] = None,
    shuffle: bool = True,
    pin_memory: Optional[bool] = None,
    class_names: Optional[Sequence[str]] = None,
    seed: int = 42,
    persistent_workers: bool = False,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
    one_view_per_lesion: bool = False,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Build deterministic loaders, with augmentation confined to training."""
    root = Path(data_dir)
    if not root.is_dir():
        raise ValueError(f"Missing {root}. Run scripts/prepare_data.py first.")

    transforms = {
        name: get_transforms(image_size, name, mean, std, augmentation_config)
        for name in SPLIT_NAMES
    }
    if _has_predefined_splits(root):
        names = list(class_names) if class_names is not None else _discover_split_class_names(root)
        groups = _check_manifest(root, names)
        datasets = {
            name: SkinDiseaseDataset(
                str(root / name),
                transform=transforms[name],
                image_size=image_size,
                class_names=names,
            )
            for name in SPLIT_NAMES
        }
        if groups and all(groups.values()):
            for dataset in datasets.values():
                dataset.group_ids = [groups[path.relative_to(root)] for path, _ in dataset.samples]
    else:
        if any((root / split).is_dir() for split in SPLIT_NAMES):
            raise ValueError(
                "Incomplete prepared dataset. Expected train, val and test directories."
            )
        if min(val_split, test_split) <= 0 or val_split + test_split >= 1:
            raise ValueError(
                "Validation and test fractions must be positive and sum to less than one."
            )
        full = SkinDiseaseDataset(data_dir, image_size=image_size, class_names=class_names)
        ratios = dict(train=1 - val_split - test_split, val=val_split, test=test_split)
        splits = _stratified_split_indices(
            list(range(len(full))), [label for _, label in full.samples], ratios, seed
        )
        datasets = {
            name: SubsetDataset(full, splits[name], transforms[name]) for name in SPLIT_NAMES
        }

    sampler = LesionSampler(datasets["train"], seed, shuffle) if one_view_per_lesion else None
    return tuple(
        DataLoader(
            datasets[name],
            batch_size=batch_size,
            shuffle=shuffle and name == 'train' and sampler is None,
            sampler=sampler if name == 'train' else None,
            num_workers=num_workers,
            persistent_workers=persistent_workers and num_workers > 0,
            worker_init_fn=_init_worker,
            pin_memory=torch.cuda.is_available() if pin_memory is None else pin_memory,
            generator=torch.Generator().manual_seed(seed + i),
        )
        for i, name in enumerate(SPLIT_NAMES)
    )


def _check_manifest(root: Path, names: List[str]) -> dict:
    """Reject label drift, stale prepared folders and recorded group overlap."""
    mapping = root / 'class_to_idx.json'
    if mapping.is_file() and json.loads(mapping.read_text()) != dict(zip(names, range(len(names)))):
        raise ValueError("Class order differs from class_to_idx.json.")
    extras = set(_discover_split_class_names(root)) - set(names)
    if extras:
        raise ValueError(f"Unexpected class folders: {sorted(extras)}")
    manifest = root / 'manifest.csv'
    if not manifest.is_file():
        return {}
    seen, expected, sources = {}, {}, set()
    with manifest.open(newline='') as handle:
        for row in csv.DictReader(handle):
            group = row.get('group_id')
            if not group and 'ham10000' in row['source_path'].lower():
                raise ValueError(
                    "Legacy HAM10000 split without lesion IDs. Re-run scripts/prepare_data.py."
                )
            if row['source_path'] in sources:
                raise ValueError("Duplicate source image in manifest.")
            sources.add(row['source_path'])
            key = group or row['source_path']
            if seen.setdefault(key, row['split']) != row['split']:
                raise ValueError(f"Group {key} appears in multiple splits.")
            relative = Path(row['split'], row['label'], Path(row['dest_path']).name)
            if relative in expected:
                raise ValueError(f"Duplicate manifest entry: {relative}")
            expected[relative] = group
    actual = {
        p.relative_to(root)
        for split in SPLIT_NAMES
        for p in (root / split).rglob('*')
        if SkinDiseaseDataset._is_image(p)
    }
    if actual != expected.keys():
        raise ValueError("Prepared images differ from manifest.csv. Rebuild the splits.")
    return expected


def _has_predefined_splits(data_path: Path) -> bool:
    """Return True when data_path contains train/val/test split folders with images."""
    split_dirs = [data_path / split for split in SPLIT_NAMES]
    if not all(path.exists() and path.is_dir() for path in split_dirs):
        return False
    return any(
        SkinDiseaseDataset._is_image(child)
        for split_dir in split_dirs
        for child in split_dir.rglob('*')
    )


def _discover_split_class_names(data_path: Path) -> List[str]:
    labels = set()
    for split in SPLIT_NAMES:
        split_dir = data_path / split
        if not split_dir.exists():
            continue
        labels.update(child.name for child in split_dir.iterdir() if child.is_dir())

    known = [label for label in SkinDiseaseDataset.DEFAULT_CLASS_NAMES if label in labels]
    custom = sorted(
        label for label in labels if label not in SkinDiseaseDataset.DEFAULT_CLASS_NAMES
    )
    return known + custom


def _split_counts(n_items: int, ratios: Dict[str, float]) -> Dict[str, int]:
    raw_counts = {split: ratios[split] * n_items for split in SPLIT_NAMES}
    counts = {split: int(raw_counts[split]) for split in SPLIT_NAMES}
    remainder = n_items - sum(counts.values())

    order = sorted(SPLIT_NAMES, key=lambda split: raw_counts[split] - counts[split], reverse=True)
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


def _stratified_split_indices(
    indices: List[int],
    labels: List[int],
    ratios: Dict[str, float],
    seed: int,
) -> Dict[str, List[int]]:
    """Split indices by label without depending on sklearn at runtime."""
    rng = random.Random(seed)
    grouped = defaultdict(list)
    for idx, label in zip(indices, labels):
        grouped[label].append(idx)

    splits = {split: [] for split in SPLIT_NAMES}
    for label_indices in grouped.values():
        rng.shuffle(label_indices)
        counts = _split_counts(len(label_indices), ratios)
        start = 0
        for split in SPLIT_NAMES:
            end = start + counts[split]
            splits[split].extend(label_indices[start:end])
            start = end

    for split_indices in splits.values():
        rng.shuffle(split_indices)

    return splits


class SubsetDataset:
    """Subset of a dataset with transforms."""

    def __init__(self, dataset, indices, transform):
        self.dataset = dataset
        self.root = dataset.root
        self.indices = indices
        self.transform = transform
        self.samples = [dataset.samples[i] for i in indices]
        self.class_names = dataset.class_names

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        actual_idx = self.indices[idx]
        img, label = self.dataset[actual_idx]
        img = self.transform(img)
        return img, label


def create_weighted_sampler(
    dataset: SkinDiseaseDataset, indices: List[int]
) -> WeightedRandomSampler:
    """Create weighted sampler for imbalanced datasets.

    Args:
        dataset: Full dataset
        indices: Indices to sample from

    Returns:
        WeightedRandomSampler
    """
    labels = [dataset.samples[i][1] for i in indices]

    class_counts = np.bincount(labels)
    class_weights = 1.0 / np.maximum(class_counts, 1)

    weights = [class_weights[label] for label in labels]

    sampler = WeightedRandomSampler(weights=weights, num_samples=len(weights), replacement=True)

    return sampler


def create_stratified_loader(
    data_dir: str,
    batch_size: int = 32,
    image_size: Tuple[int, int] = (224, 224),
    num_workers: int = 4,
    mode: str = 'train',
    augmentation_config: Optional[dict] = None,
    class_names: Optional[Sequence[str]] = None,
) -> DataLoader:
    """Create a single stratified data loader.

    Args:
        data_dir: Root directory
        batch_size: Batch size
        image_size: Image size
        num_workers: Number of workers
        mode: 'train', 'val', or 'test'
        augmentation_config: Augmentation settings

    Returns:
        DataLoader
    """
    transform = get_transforms(
        image_size=image_size, mode=mode, augmentation_config=augmentation_config
    )

    dataset = SkinDiseaseDataset(
        root=data_dir, transform=transform, image_size=image_size, class_names=class_names
    )

    shuffle = mode == 'train'

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=_init_worker,
        drop_last=mode == 'train',
    )

    return loader


def get_class_weights(
    data_dir: str, num_classes: int = 7, class_names: Optional[Sequence[str]] = None
) -> torch.Tensor:
    """Calculate class weights for imbalanced datasets.

    Args:
        data_dir: Root directory
        num_classes: Number of classes

    Returns:
        Tensor of class weights
    """
    dataset = SkinDiseaseDataset(root=data_dir, class_names=class_names)
    counts = dataset.get_class_counts()

    num_classes = min(num_classes, len(dataset.class_names))
    class_counts = [counts[dataset.idx_to_class[i]] for i in range(num_classes)]
    class_counts = np.array(class_counts, dtype=np.float32)

    weights = 1.0 / (class_counts + 1e-6)
    weights = weights / weights.sum() * num_classes

    return torch.FloatTensor(weights)
