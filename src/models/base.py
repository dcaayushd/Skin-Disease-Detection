"""Base Model Interface"""

from abc import ABC, abstractmethod
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Optional, Dict, Any
import torch
import torch.nn as nn


class BaseModel(nn.Module, ABC):
    """Abstract base class for all models."""

    def __init__(self, num_classes: int = 7, dropout: float = 0.5):
        super().__init__()
        self.num_classes = num_classes
        self.dropout_rate = dropout

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        pass

    def get_num_parameters(self) -> int:
        """Return total number of parameters."""
        return sum(p.numel() for p in self.parameters())

    def get_trainable_parameters(self) -> int:
        """Return number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def freeze_backbone(self):
        """Freeze all parameters except the final layer."""
        for name, param in self.named_parameters():
            if 'fc' not in name and 'classifier' not in name:
                param.requires_grad = False

    def unfreeze_all(self):
        """Unfreeze all parameters."""
        for param in self.parameters():
            param.requires_grad = True

    def get_feature_extractor(self) -> nn.Module:
        """Return the feature extractor part of the model."""
        return self.features if hasattr(self, 'features') else self.backbone

    def get_classifier(self) -> nn.Module:
        """Return the classifier part of the model."""
        if hasattr(self, 'fc'):
            return self.fc
        elif hasattr(self, 'classifier'):
            return self.classifier
        else:
            raise AttributeError("No classifier found")

    def summary(self) -> Dict[str, Any]:
        """Return model summary."""
        return {
            'num_classes': self.num_classes,
            'total_params': self.get_num_parameters(),
            'trainable_params': self.get_trainable_parameters(),
            'dropout': self.dropout_rate,
        }


def atomic_save(checkpoint: dict, path):
    """Publish a complete checkpoint, even when inference reads concurrently."""
    destination = Path(path)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(checkpoint, temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


class ModelCheckpoint:
    """Utilities for saving/loading model checkpoints."""

    @staticmethod
    def save(
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        loss: float,
        accuracy: float,
        path: str,
        **kwargs,
    ):
        """Save model checkpoint."""
        checkpoint = {
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'epoch': epoch,
            'loss': loss,
            'accuracy': accuracy,
            **kwargs,
        }
        atomic_save(checkpoint, path)

    @staticmethod
    def load(
        model: nn.Module, optimizer: Optional[torch.optim.Optimizer], path: str, device: str = 'cpu'
    ) -> Dict[str, Any]:
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint['model_state_dict'])

        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        return checkpoint


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    """Count model parameters."""
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def model_size_mb(model: nn.Module) -> float:
    """Calculate model size in MB."""
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    size_mb = (param_size + buffer_size) / 1024 / 1024
    return size_mb
