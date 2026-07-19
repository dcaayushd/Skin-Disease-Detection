"""Data Transforms and Augmentation Pipeline"""

from typing import Optional, List, Tuple
import torch
from torchvision import transforms
from torchvision.transforms import functional as TF


# ImageNet normalization constants
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(
    image_size: Tuple[int, int] = (224, 224),
    mode: str = 'train',
    mean: List[float] = IMAGENET_MEAN,
    std: List[float] = IMAGENET_STD,
    augmentation_config: Optional[dict] = None
) -> transforms.Compose:
    """Get transform pipeline for training/validation/test.

    Args:
        image_size: Target image size (H, W)
        mode: 'train', 'val', or 'test'
        mean: Normalization mean
        std: Normalization std
        augmentation_config: Custom augmentation params

    Returns:
        Composed transforms
    """
    if mode == 'train':
        return get_train_transforms(image_size, mean, std, augmentation_config)
    elif mode == 'val':
        return get_val_transforms(image_size, mean, std)
    elif mode == 'test':
        return get_test_transforms(image_size, mean, std)
    else:
        raise ValueError(f"Unknown mode: {mode}")


def get_train_transforms(
    image_size: Tuple[int, int] = (224, 224),
    mean: List[float] = IMAGENET_MEAN,
    std: List[float] = IMAGENET_STD,
    config: Optional[dict] = None
) -> transforms.Compose:
    """Get training transforms with augmentation."""
    if config is None:
        config = {
            'horizontal_flip': True,
            'vertical_flip': True,
            'rotation': 15,
            'color_jitter': 0.2,
            'random_erasing': 0.2
        }

    transform_list = [
        transforms.Resize(image_size),
    ]

    min_area = config.get('min_crop_area', 1.0)
    if not 0 < min_area <= 1:
        raise ValueError("min_crop_area must be in (0, 1].")
    if min_area < 1:
        ratio = image_size[1] / image_size[0]
        transform_list.append(
            transforms.RandomResizedCrop(image_size, scale=(min_area, 1.0), ratio=(ratio, ratio))
        )

    if config.get('horizontal_flip', False):
        transform_list.append(transforms.RandomHorizontalFlip(p=0.5))

    if config.get('vertical_flip', False):
        transform_list.append(transforms.RandomVerticalFlip(p=0.5))

    if config.get('quarter_turn', False):
        if image_size[0] != image_size[1]:
            raise ValueError("quarter_turn requires a square input.")
        # Combined with independent flips this samples all eight square symmetries.
        transform_list.append(transforms.RandomApply([transforms.RandomRotation((90, 90))], p=0.5))

    if config.get('rotation', 0) > 0:
        transform_list.append(
            transforms.RandomRotation(degrees=config['rotation'])
        )

    if config.get('color_jitter', 0) > 0:
        transform_list.append(transforms.ColorJitter(
            brightness=config['color_jitter'],
            contrast=config['color_jitter'],
            saturation=config['color_jitter'],
            hue=config['color_jitter'] / 2
        ))

    if config.get('affine', False):
        transform_list.append(transforms.RandomAffine(
            degrees=0,
            translate=(0.1, 0.1),
            scale=(0.9, 1.1)
        ))

    transform_list.append(transforms.ToTensor())

    if config.get('random_erasing', 0) > 0:
        transform_list.append(
            transforms.RandomErasing(
                p=config['random_erasing'],
                scale=(0.02, 0.2),
                ratio=(0.3, 3.3)
            )
        )

    transform_list.append(transforms.Normalize(mean=mean, std=std))

    return transforms.Compose(transform_list)


def get_val_transforms(
    image_size: Tuple[int, int] = (224, 224),
    mean: List[float] = IMAGENET_MEAN,
    std: List[float] = IMAGENET_STD
) -> transforms.Compose:
    """Get validation transforms (no augmentation)."""
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])


def get_test_transforms(
    image_size: Tuple[int, int] = (224, 224),
    mean: List[float] = IMAGENET_MEAN,
    std: List[float] = IMAGENET_STD
) -> transforms.Compose:
    """Get test transforms (same as validation)."""
    return get_val_transforms(image_size, mean, std)


class Cutout:
    """Cutout augmentation: randomly mask out square regions."""

    def __init__(self, n_holes: int = 1, length: int = 16):
        self.n_holes = n_holes
        self.length = length

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        """Apply cutout to tensor image."""
        import torch
        h, w = img.size(1), img.size(2)
        mask = torch.ones((h, w), dtype=img.dtype)

        for _ in range(self.n_holes):
            y = torch.randint(0, h, (1,)).item()
            x = torch.randint(0, w, (1,)).item()

            y1 = max(0, y - self.length // 2)
            y2 = min(h, y + self.length // 2)
            x1 = max(0, x - self.length // 2)
            x2 = min(w, x + self.length // 2)

            mask[y1:y2, x1:x2] = 0

        mask = mask.expand_as(img)
        return img * mask


class Mixup:
    """Mixup augmentation for batch processing."""

    def __init__(self, alpha: float = 0.2):
        self.alpha = alpha

    def __call__(self, batch_x: torch.Tensor, batch_y: torch.Tensor):
        """Apply mixup to a batch."""
        import torch
        if self.alpha > 0:
            lam = torch.distributions.Beta(self.alpha, self.alpha).sample()
        else:
            lam = 1.0

        batch_size = batch_x.size(0)
        index = torch.randperm(batch_size).to(batch_x.device)

        mixed_x = lam * batch_x + (1 - lam) * batch_x[index]
        y_a, y_b = batch_y, batch_y[index]

        return mixed_x, y_a, y_b, lam


class GaussianBlur:
    """Gaussian blur augmentation."""

    def __init__(self, sigma: Tuple[float, float] = (0.1, 2.0)):
        self.sigma = sigma

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        """Apply Gaussian blur to tensor image."""
        sigma = torch.empty(1).uniform_(self.sigma[0], self.sigma[1]).item()
        return TF.gaussian_blur(img, kernel_size=5, sigma=sigma)


def denormalize(
    tensor: torch.Tensor,
    mean: List[float] = IMAGENET_MEAN,
    std: List[float] = IMAGENET_STD
) -> torch.Tensor:
    """Denormalize a normalized tensor image."""
    import torch
    mean = torch.tensor(mean).view(-1, 1, 1)
    std = torch.tensor(std).view(-1, 1, 1)
    return tensor * std + mean
