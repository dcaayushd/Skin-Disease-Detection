"""Custom Dataset for Skin Disease Classification"""

from pathlib import Path
from typing import Optional, Callable, Tuple, List, Sequence, Any

from torch.utils.data import Dataset
from PIL import Image
import pandas as pd


class SkinDiseaseDataset(Dataset):
    """Dataset class for skin disease images.

    Supports folder-based structure and CSV-based metadata.
    Expected folder structure:
        root/class_name/image1.jpg
        root/class_name/image2.jpg

    Or CSV structure:
        image_path, label
    """

    DEFAULT_CLASS_NAMES = [
        'melanoma',
        'melanocytic_nevus',
        'basal_cell_carcinoma',
        'actinic_keratosis',
        'benign_keratosis',
        'dermatofibroma',
        'vascular_lesion'
    ]
    CLASS_NAMES = DEFAULT_CLASS_NAMES
    IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}

    def __init__(
        self,
        root: str,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        loader: str = 'folder',
        csv_path: Optional[str] = None,
        image_size: Tuple[int, int] = (224, 224),
        class_names: Optional[Sequence[str]] = None
    ):
        """Initialize dataset.

        Args:
            root: Root directory or path to CSV file
            transform: Transform to apply to images
            target_transform: Transform to apply to labels
            loader: 'folder' or 'csv'
            csv_path: Path to CSV file (if loader='csv')
            image_size: Target image size (H, W)
            class_names: Optional explicit class order. If omitted, known
                medical classes are used when present; otherwise class folders
                are discovered in sorted order.
        """
        self.root = Path(root)
        self.transform = transform
        self.target_transform = target_transform
        self.image_size = image_size
        self.loader = loader

        if not self.root.exists():
            raise ValueError(f"Dataset root does not exist: {self.root}")

        if class_names is None and loader == 'folder':
            class_names = self._discover_folder_classes()
        elif class_names is None:
            class_names = self.DEFAULT_CLASS_NAMES

        self.class_names = list(class_names)
        self.CLASS_NAMES = self.class_names
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.class_names)}
        self.idx_to_class = {idx: cls for cls, idx in self.class_to_idx.items()}

        if loader == 'folder':
            self.samples = self._load_from_folder()
        elif loader == 'csv':
            self.samples = self._load_from_csv(csv_path)
        else:
            raise ValueError(f"Unknown loader: {loader}")

        if len(self.samples) == 0:
            raise ValueError(f"No images found in {root}")

    def _discover_folder_classes(self) -> List[str]:
        """Discover class directories while preserving known medical label order."""
        if not self.root.exists():
            return list(self.DEFAULT_CLASS_NAMES)

        discovered = [
            path.name for path in sorted(self.root.iterdir())
            if path.is_dir() and any(self._is_image(child) for child in path.rglob('*'))
        ]

        if not discovered:
            return list(self.DEFAULT_CLASS_NAMES)

        discovered_set = set(discovered)
        known = [name for name in self.DEFAULT_CLASS_NAMES if name in discovered_set]
        custom = sorted(name for name in discovered if name not in self.DEFAULT_CLASS_NAMES)
        return known + custom

    @classmethod
    def _is_image(cls, path: Path) -> bool:
        """Return whether a path is a supported image file."""
        return path.is_file() and path.suffix.lower() in cls.IMAGE_EXTENSIONS

    def _load_from_folder(self) -> List[Tuple[Path, int]]:
        """Load images from folder structure."""
        samples = []
        for class_name in self.class_names:
            class_dir = self.root / class_name
            if not class_dir.exists():
                continue
            class_idx = self.class_to_idx[class_name]
            for img_path in class_dir.rglob('*'):
                if self._is_image(img_path):
                    samples.append((img_path, class_idx))
        return samples

    def _load_from_csv(self, csv_path: str) -> List[Tuple[Path, int]]:
        """Load images from CSV file."""
        if csv_path is None:
            raise ValueError("csv_path is required when loader='csv'")

        csv_path = Path(csv_path)
        if not csv_path.exists():
            raise ValueError(f"CSV file does not exist: {csv_path}")

        df = pd.read_csv(csv_path)
        required_columns = {'image_path', 'label'}
        missing_columns = required_columns - set(df.columns)
        if missing_columns:
            raise ValueError(f"CSV file missing columns: {sorted(missing_columns)}")

        samples = []
        unknown_labels = set()
        for _, row in df.iterrows():
            img_path = Path(row['image_path'])
            if not img_path.is_absolute():
                root_relative = self.root / img_path
                csv_relative = csv_path.parent / img_path
                img_path = root_relative if root_relative.exists() else csv_relative

            label_name = str(row['label'])
            label = self.class_to_idx.get(label_name, -1)
            if label >= 0 and self._is_image(img_path):
                samples.append((img_path, label))
            elif label < 0:
                unknown_labels.add(label_name)

        if unknown_labels:
            raise ValueError(
                f"CSV contains unknown labels: {sorted(unknown_labels)}. "
                f"Known labels: {self.class_names}"
            )

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[Any, int]:
        """Get a single sample.

        Returns:
            Tuple of (image tensor, label)
        """
        img_path, label = self.samples[idx]

        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            raise RuntimeError(f"Failed to load image {img_path}: {e}")

        if self.transform:
            image = self.transform(image)

        if self.target_transform:
            label = self.target_transform(label)

        return image, label

    def get_class_counts(self) -> dict:
        """Return count of samples per class."""
        counts = {cls: 0 for cls in self.class_names}
        for _, label in self.samples:
            class_name = self.idx_to_class[label]
            counts[class_name] += 1
        return counts

    def get_class_distribution(self) -> dict:
        """Return normalized distribution of classes."""
        total = len(self.samples)
        counts = self.get_class_counts()
        return {cls: count / total for cls, count in counts.items()}


class HAM10000Dataset(SkinDiseaseDataset):
    """Specialized dataset for HAM10000 challenge."""

    METADATA_URL = "https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000"

    LESION_TYPES = {
        'akiec': 'actinic_keratosis',
        'bcc': 'basal_cell_carcinoma',
        'bkl': 'benign_keratosis',
        'df': 'dermatofibroma',
        'mel': 'melanoma',
        'nv': 'melanocytic_nevus',
        'vasc': 'vascular_lesion'
    }

    def __init__(self, root: str, transform: Optional[Callable] = None, **kwargs):
        """Initialize HAM10000 dataset."""
        super().__init__(root, transform=transform, loader='csv', **kwargs)

    def _load_from_csv(self, csv_path: str = None) -> List[Tuple[Path, int]]:
        """Load HAM10000 metadata."""
        if csv_path is None:
            csv_path = self.root / "HAM10000_metadata.csv"

        df = pd.read_csv(csv_path)
        samples = []
        image_index = self._index_images()

        for _, row in df.iterrows():
            img_id = row['image_id']
            lesion_type = row['dx']
            class_name = self.LESION_TYPES.get(lesion_type)

            if class_name is None:
                continue

            img_path = image_index.get(img_id)
            if img_path is not None and img_path.exists():
                label = self.class_to_idx[class_name]
                samples.append((img_path, label))

        return samples

    def _index_images(self) -> dict:
        """Index common HAM10000 image folder layouts by image id."""
        image_roots = [
            self.root / "HAM10000_images",
            self.root / "HAM10000_images_part_1",
            self.root / "HAM10000_images_part_2",
            self.root,
        ]
        index = {}
        for image_root in image_roots:
            if not image_root.exists():
                continue
            for img_path in image_root.rglob('*'):
                if self._is_image(img_path):
                    index.setdefault(img_path.stem, img_path)
        return index


class ISICDataset(SkinDiseaseDataset):
    """Specialized dataset for ISIC Archive."""

    def __init__(self, root: str, transform: Optional[Callable] = None, **kwargs):
        """Initialize ISIC dataset."""
        super().__init__(root, transform=transform, loader='folder', **kwargs)
