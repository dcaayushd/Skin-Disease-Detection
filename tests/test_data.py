"""Unit tests for Data module"""

import os
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.dataset import SkinDiseaseDataset
from src.data.transforms import (
    get_transforms,
    get_train_transforms,
    get_val_transforms,
    Cutout,
    Mixup
)
from src.data.loader import create_data_loaders, get_class_weights


class TestDataset(unittest.TestCase):
    """Test SkinDiseaseDataset class."""

    def setUp(self):
        """Create temporary directory with test images."""
        self.temp_dir = tempfile.mkdtemp()
        self.num_classes = 7

        for class_idx in range(self.num_classes):
            class_dir = Path(self.temp_dir) / f"class_{class_idx}"
            class_dir.mkdir()

            for img_idx in range(3):
                img = Image.new('RGB', (100, 100), color=(class_idx * 30, img_idx * 40, 100))
                img.save(class_dir / f"img_{img_idx}.jpg")

    def tearDown(self):
        """Clean up temporary files."""
        import shutil
        shutil.rmtree(self.temp_dir)

    def test_dataset_creation(self):
        """Test dataset can be created."""
        dataset = SkinDiseaseDataset(
            root=self.temp_dir,
            image_size=(224, 224)
        )
        self.assertEqual(len(dataset), 21)

    def test_dataset_getitem(self):
        """Test dataset __getitem__ returns correct format."""
        dataset = SkinDiseaseDataset(
            root=self.temp_dir,
            image_size=(224, 224)
        )

        image, label = dataset[0]
        self.assertIsInstance(image, Image.Image)
        self.assertIsInstance(label, int)
        self.assertGreaterEqual(label, 0)
        self.assertLess(label, self.num_classes)

    def test_dataset_getitem_with_transform(self):
        """Test dataset returns tensors when a transform is configured."""
        dataset = SkinDiseaseDataset(
            root=self.temp_dir,
            transform=get_transforms(mode='test'),
            image_size=(224, 224)
        )

        image, label = dataset[0]
        self.assertIsInstance(image, torch.Tensor)
        self.assertEqual(image.shape, (3, 224, 224))
        self.assertIsInstance(label, int)

    def test_class_counts(self):
        """Test class counts method."""
        dataset = SkinDiseaseDataset(root=self.temp_dir)
        counts = dataset.get_class_counts()

        self.assertEqual(len(counts), self.num_classes)
        for count in counts.values():
            self.assertEqual(count, 3)

    def test_invalid_path(self):
        """Test dataset raises error for invalid path."""
        with self.assertRaises(ValueError):
            SkinDiseaseDataset(root='/nonexistent/path')


class TestTransforms(unittest.TestCase):
    """Test data transformation functions."""

    def test_get_train_transforms(self):
        """Test training transforms."""
        transform = get_transforms(mode='train')
        self.assertIsNotNone(transform)

    def test_get_val_transforms(self):
        """Test validation transforms."""
        transform = get_transforms(mode='val')
        self.assertIsNotNone(transform)

    def test_get_test_transforms(self):
        """Test test transforms."""
        transform = get_transforms(mode='test')
        self.assertIsNotNone(transform)

    def test_custom_image_size(self):
        """Test custom image size."""
        transform = get_transforms(image_size=(128, 128), mode='train')
        self.assertIsNotNone(transform)

    def test_custom_config(self):
        """Test custom augmentation config."""
        config = {
            'horizontal_flip': True,
            'vertical_flip': True,
            'rotation': 30,
            'color_jitter': 0.3,
            'random_erasing': 0.1
        }
        transform = get_transforms(mode='train', augmentation_config=config)
        self.assertIsNotNone(transform)

    def test_transform_applies_to_image(self):
        """Test transform can be applied to PIL image."""
        transform = get_transforms(mode='test')
        img = Image.new('RGB', (100, 100), color=(100, 100, 100))

        result = transform(img)
        self.assertIsInstance(result, torch.Tensor)
        self.assertEqual(result.shape, (3, 224, 224))

    def test_cutout_transform(self):
        """Test Cutout augmentation."""
        cutout = Cutout(n_holes=2, length=16)
        tensor = torch.randn(3, 224, 224)

        result = cutout(tensor)
        self.assertEqual(result.shape, tensor.shape)

    def test_mixup_transform(self):
        """Test Mixup augmentation."""
        mixup = Mixup(alpha=0.2)
        batch_x = torch.randn(4, 3, 224, 224)
        batch_y = torch.tensor([0, 1, 2, 3])

        mixed_x, y_a, y_b, lam = mixup(batch_x, batch_y)
        self.assertEqual(mixed_x.shape, batch_x.shape)


class TestDataLoader(unittest.TestCase):
    """Test DataLoader utilities."""

    def setUp(self):
        """Create temporary directory."""
        self.temp_dir = tempfile.mkdtemp()

        for class_idx in range(7):
            class_dir = Path(self.temp_dir) / f"class_{class_idx}"
            class_dir.mkdir()

            for img_idx in range(5):
                img = Image.new('RGB', (100, 100))
                img.save(class_dir / f"img_{img_idx}.jpg")

    def tearDown(self):
        """Clean up."""
        import shutil
        shutil.rmtree(self.temp_dir)

    def test_create_data_loaders(self):
        """Test data loaders creation."""
        train_loader, val_loader, test_loader = create_data_loaders(
            data_dir=self.temp_dir,
            batch_size=4,
            image_size=(224, 224),
            num_workers=0
        )

        self.assertIsNotNone(train_loader)
        self.assertIsNotNone(val_loader)
        self.assertIsNotNone(test_loader)

    def test_data_loader_batch(self):
        """Test data loader returns correct batch size."""
        train_loader, _, _ = create_data_loaders(
            data_dir=self.temp_dir,
            batch_size=4,
            image_size=(224, 224),
            num_workers=0
        )

        batch = next(iter(train_loader))
        images, labels = batch

        self.assertEqual(images.shape[0], 4)
        self.assertEqual(images.shape[1], 3)
        self.assertEqual(labels.shape[0], 4)

    def test_class_weights(self):
        """Test class weights calculation."""
        weights = get_class_weights(self.temp_dir, num_classes=7)
        self.assertEqual(weights.shape[0], 7)


if __name__ == '__main__':
    unittest.main()
