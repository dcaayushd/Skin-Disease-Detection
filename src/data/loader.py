"""DataLoader Utilities"""

import random
from collections import defaultdict
from typing import Optional, Tuple, List, Sequence, Dict
from pathlib import Path

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
import numpy as np

from .dataset import SkinDiseaseDataset
from .transforms import get_transforms


SPLIT_NAMES = ('train', 'val', 'test')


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
    seed: int = 42
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train, validation, and test data loaders.

    Args:
        data_dir: Root directory containing data
        batch_size: Batch size
        image_size: Target image size
        num_workers: Number of worker processes
        val_split: Fraction of data for validation
        test_split: Fraction of data for testing
        augmentation_config: Augmentation settings
        shuffle: Whether to shuffle data
        pin_memory: Pin memory for faster GPU transfer
        class_names: Optional explicit class order
        seed: Random seed for unsplit dataset splitting

    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    data_path = Path(data_dir)
    if not data_path.exists():
        raise ValueError(f"Data directory does not exist: {data_path}")

    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    if _has_predefined_splits(data_path):
        return _create_loaders_from_predefined_splits(
            data_path=data_path,
            batch_size=batch_size,
            image_size=image_size,
            num_workers=num_workers,
            augmentation_config=augmentation_config,
            shuffle=shuffle,
            pin_memory=pin_memory,
            class_names=class_names,
        )

    full_dataset = SkinDiseaseDataset(
        root=data_dir,
        transform=None,
        image_size=image_size,
        class_names=class_names
    )

    indices = list(range(len(full_dataset)))
    labels = [label for _, label in full_dataset.samples]

    test_val_size = val_split + test_split
    if test_val_size >= 1.0 or test_val_size <= 0.0:
        raise ValueError("val_split + test_split must be between 0 and 1")

    split_ratios = {
        'train': 1.0 - test_val_size,
        'val': val_split,
        'test': test_split,
    }
    split_indices = _stratified_split_indices(indices, labels, split_ratios, seed=seed)

    train_dataset = SubsetDataset(full_dataset, split_indices['train'], image_size, augmentation_config)
    val_dataset = SubsetDataset(full_dataset, split_indices['val'], image_size, None, mode='val')
    test_dataset = SubsetDataset(full_dataset, split_indices['test'], image_size, None, mode='test')

    return _build_data_loaders(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle,
        pin_memory=pin_memory,
    )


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


def _create_loaders_from_predefined_splits(
    data_path: Path,
    batch_size: int,
    image_size: Tuple[int, int],
    num_workers: int,
    augmentation_config: Optional[dict],
    shuffle: bool,
    pin_memory: bool,
    class_names: Optional[Sequence[str]],
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create loaders from prepared train/val/test folders."""
    if class_names is None:
        class_names = _discover_split_class_names(data_path)

    train_dataset = SkinDiseaseDataset(
        root=str(data_path / 'train'),
        transform=get_transforms(image_size=image_size, mode='train', augmentation_config=augmentation_config),
        image_size=image_size,
        class_names=class_names,
    )
    val_dataset = SkinDiseaseDataset(
        root=str(data_path / 'val'),
        transform=get_transforms(image_size=image_size, mode='val'),
        image_size=image_size,
        class_names=class_names,
    )
    test_dataset = SkinDiseaseDataset(
        root=str(data_path / 'test'),
        transform=get_transforms(image_size=image_size, mode='test'),
        image_size=image_size,
        class_names=class_names,
    )

    return _build_data_loaders(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle,
        pin_memory=pin_memory,
    )


def _discover_split_class_names(data_path: Path) -> List[str]:
    labels = set()
    for split in SPLIT_NAMES:
        split_dir = data_path / split
        if not split_dir.exists():
            continue
        labels.update(child.name for child in split_dir.iterdir() if child.is_dir())

    known = [label for label in SkinDiseaseDataset.DEFAULT_CLASS_NAMES if label in labels]
    custom = sorted(label for label in labels if label not in SkinDiseaseDataset.DEFAULT_CLASS_NAMES)
    return known + custom


def _build_data_loaders(
    train_dataset,
    val_dataset,
    test_dataset,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    pin_memory: bool,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create torch DataLoader instances with production-safe defaults."""
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    return train_loader, val_loader, test_loader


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

    def __init__(
        self,
        dataset: SkinDiseaseDataset,
        indices: List[int],
        image_size: Tuple[int, int],
        augmentation_config: Optional[dict],
        mode: str = 'train'
    ):
        self.dataset = dataset
        self.indices = indices
        self.transform = get_transforms(
            image_size=image_size,
            mode=mode,
            augmentation_config=augmentation_config
        )

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        actual_idx = self.indices[idx]
        img, label = self.dataset[actual_idx]
        img = self.transform(img)
        return img, label


def create_weighted_sampler(
    dataset: SkinDiseaseDataset,
    indices: List[int]
) -> WeightedRandomSampler:
    """Create weighted sampler for imbalanced datasets.

    Args:
        dataset: Full dataset
        indices: Indices to sample from

    Returns:
        WeightedRandomSampler
    """
    labels = [dataset[i][1] for i in indices]

    class_counts = np.bincount(labels)
    class_weights = 1.0 / class_counts

    weights = [class_weights[label] for label in labels]

    sampler = WeightedRandomSampler(
        weights=weights,
        num_samples=len(weights),
        replacement=True
    )

    return sampler


def create_stratified_loader(
    data_dir: str,
    batch_size: int = 32,
    image_size: Tuple[int, int] = (224, 224),
    num_workers: int = 4,
    mode: str = 'train',
    augmentation_config: Optional[dict] = None,
    class_names: Optional[Sequence[str]] = None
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
        image_size=image_size,
        mode=mode,
        augmentation_config=augmentation_config
    )

    dataset = SkinDiseaseDataset(
        root=data_dir,
        transform=transform,
        image_size=image_size,
        class_names=class_names
    )

    shuffle = mode == 'train'

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=mode == 'train'
    )

    return loader


def get_class_weights(
    data_dir: str,
    num_classes: int = 7,
    class_names: Optional[Sequence[str]] = None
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
