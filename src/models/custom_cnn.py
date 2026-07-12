"""Custom CNN Architecture for Skin Disease Detection"""

from typing import Optional, List
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseModel


class ConvBlock(nn.Module):
    """Convolutional block: Conv2d -> BatchNorm -> ReLU"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        use_bn: bool = True
    ):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        ]
        if use_bn:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))

        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CustomCNN(BaseModel):
    """Custom CNN for skin disease classification.

    Architecture:
        - 4 Conv blocks with increasing channels (32 -> 64 -> 128 -> 256)
        - MaxPool after each block
        - Global Average Pooling
        - Dropout
        - Dense layer -> ReLU -> Dropout
        - Output layer
    """

    def __init__(
        self,
        num_classes: int = 7,
        input_channels: int = 3,
        dropout: float = 0.5,
        use_bn: bool = True,
        hidden_dim: int = 256
    ):
        """Initialize Custom CNN.

        Args:
            num_classes: Number of output classes
            input_channels: Number of input channels (3 for RGB)
            dropout: Dropout rate
            use_bn: Use batch normalization
            hidden_dim: Hidden layer dimension
        """
        super().__init__(num_classes, dropout)

        self.features = nn.Sequential(
            ConvBlock(input_channels, 32, use_bn=use_bn),
            nn.MaxPool2d(2, 2),
            ConvBlock(32, 64, use_bn=use_bn),
            nn.MaxPool2d(2, 2),
            ConvBlock(64, 128, use_bn=use_bn),
            nn.MaxPool2d(2, 2),
            ConvBlock(128, 256, use_bn=use_bn),
            nn.MaxPool2d(2, 2)
        )

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(256, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.6),
            nn.Linear(hidden_dim, num_classes)
        )

        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize weights using He initialization."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        x = self.features(x)
        x = self.global_pool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


class DeepSkinCNN(BaseModel):
    """Deeper CNN variant with residual-like connections."""

    def __init__(
        self,
        num_classes: int = 7,
        dropout: float = 0.5,
        hidden_dim: int = 512
    ):
        super().__init__(num_classes, dropout)

        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )

        self.conv4 = nn.Sequential(
            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(512, hidden_dim),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(hidden_dim),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim, num_classes)
        )

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.global_pool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


class LightweightCNN(BaseModel):
    """Lightweight CNN for mobile/edge deployment."""

    def __init__(
        self,
        num_classes: int = 7,
        dropout: float = 0.3
    ):
        super().__init__(num_classes, dropout)

        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),

            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.global_pool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


def get_custom_model(
    architecture: str = 'custom_cnn',
    num_classes: int = 7,
    **kwargs
) -> BaseModel:
    """Get custom CNN model by name.

    Args:
        architecture: Model name ('custom_cnn', 'deep_skin', 'lightweight')
        num_classes: Number of classes
        **kwargs: Additional arguments

    Returns:
        Model instance
    """
    models = {
        'custom_cnn': CustomCNN,
        'deep_skin': DeepSkinCNN,
        'lightweight': LightweightCNN
    }

    if architecture not in models:
        raise ValueError(f"Unknown architecture: {architecture}")

    return models[architecture](num_classes=num_classes, **kwargs)