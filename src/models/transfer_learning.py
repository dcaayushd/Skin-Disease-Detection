"""Transfer Learning Models with Pre-trained Architectures"""

from typing import Dict, Any
import torch
import torch.nn as nn
from torchvision import models

from .base import BaseModel


class TransferLearningModel(BaseModel):
    """Base class for transfer learning models."""

    def __init__(
        self,
        base_model: nn.Module,
        num_classes: int,
        dropout: float = 0.5,
        freeze_backbone: bool = False
    ):
        super().__init__(num_classes, dropout)
        self.base_model = base_model
        self._replace_classifier()

        if freeze_backbone:
            self.freeze_backbone()

    def _replace_classifier(self):
        """Replace the classifier head."""
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_model(x)


class ResNetTransferModel(TransferLearningModel):
    """ResNet transfer learning model."""

    ARCHITECTURES = {
        'resnet18': models.resnet18,
        'resnet34': models.resnet34,
        'resnet50': models.resnet50,
        'resnet101': models.resnet101,
        'resnet152': models.resnet152
    }

    def __init__(
        self,
        architecture: str = 'resnet50',
        num_classes: int = 7,
        pretrained: bool | str = True,
        dropout: float = 0.5,
        freeze_backbone: bool = False
    ):
        if architecture not in self.ARCHITECTURES:
            raise ValueError(f"Unknown ResNet: {architecture}")

        weights = pretrained if isinstance(pretrained, str) else ('IMAGENET1K_V1' if pretrained else None)
        base_model = self.ARCHITECTURES[architecture](weights=weights)

        super().__init__(base_model, num_classes, dropout, freeze_backbone)
        self.frozen_blocks = ()

    def freeze_early_blocks(self, count):
        """Freeze the stem, then residual stages in order, including BatchNorm buffers."""
        if type(count) is not int or count < 0 or count > 5:
            raise ValueError("freeze_blocks must be between 0 and 5.")
        base = self.base_model
        blocks = ((base.conv1, base.bn1), (base.layer1,), (base.layer2,),
                  (base.layer3,), (base.layer4,))
        for module in self.frozen_blocks:
            module.requires_grad_(True)
            module.train(self.training)
        self.frozen_blocks = tuple(module for block in blocks[:count] for module in block)
        for module in self.frozen_blocks:
            module.requires_grad_(False)
            module.eval()

    def train(self, mode=True):
        super().train(mode)
        for module in self.frozen_blocks:
            module.eval()
        return self

    def _replace_classifier(self):
        in_features = self.base_model.fc.in_features
        self.base_model.fc = nn.Sequential(
            nn.Dropout(self.dropout_rate),
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate * 0.5),
            nn.Linear(256, self.num_classes)
        )


class EfficientNetTransferModel(TransferLearningModel):
    """EfficientNet transfer learning model."""

    ARCHITECTURES = {
        'efficientnet_b0': models.efficientnet_b0,
        'efficientnet_b1': models.efficientnet_b1,
        'efficientnet_b2': models.efficientnet_b2,
        'efficientnet_b3': models.efficientnet_b3,
        'efficientnet_b4': models.efficientnet_b4,
        'efficientnet_b5': models.efficientnet_b5,
    }

    def __init__(
        self,
        architecture: str = 'efficientnet_b0',
        num_classes: int = 7,
        pretrained: bool = True,
        dropout: float = 0.5,
        freeze_backbone: bool = False
    ):
        if architecture not in self.ARCHITECTURES:
            raise ValueError(f"Unknown EfficientNet: {architecture}")

        weights = 'IMAGENET1K_V1' if pretrained else None
        base_model = self.ARCHITECTURES[architecture](weights=weights)

        super().__init__(base_model, num_classes, dropout, freeze_backbone)

    def _replace_classifier(self):
        in_features = self.base_model.classifier[1].in_features
        self.base_model.classifier = nn.Sequential(
            nn.Dropout(self.dropout_rate),
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate * 0.5),
            nn.Linear(256, self.num_classes)
        )


class DenseNetTransferModel(TransferLearningModel):
    """DenseNet transfer learning model."""

    ARCHITECTURES = {
        'densenet121': models.densenet121,
        'densenet169': models.densenet169,
        'densenet201': models.densenet201,
    }

    def __init__(
        self,
        architecture: str = 'densenet121',
        num_classes: int = 7,
        pretrained: bool = True,
        dropout: float = 0.5,
        freeze_backbone: bool = False
    ):
        if architecture not in self.ARCHITECTURES:
            raise ValueError(f"Unknown DenseNet: {architecture}")

        weights = 'IMAGENET1K_V1' if pretrained else None
        base_model = self.ARCHITECTURES[architecture](weights=weights)

        super().__init__(base_model, num_classes, dropout, freeze_backbone)

    def _replace_classifier(self):
        in_features = self.base_model.classifier.in_features
        self.base_model.classifier = nn.Sequential(
            nn.Dropout(self.dropout_rate),
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate * 0.5),
            nn.Linear(256, self.num_classes)
        )


class VGGTransferModel(TransferLearningModel):
    """VGG transfer learning model."""

    ARCHITECTURES = {
        'vgg11': models.vgg11,
        'vgg13': models.vgg13,
        'vgg16': models.vgg16,
        'vgg19': models.vgg19,
    }

    def __init__(
        self,
        architecture: str = 'vgg16',
        num_classes: int = 7,
        pretrained: bool = True,
        dropout: float = 0.5,
        freeze_backbone: bool = False
    ):
        if architecture not in self.ARCHITECTURES:
            raise ValueError(f"Unknown VGG: {architecture}")

        weights = 'IMAGENET1K_V1' if pretrained else None
        base_model = self.ARCHITECTURES[architecture](weights=weights)

        super().__init__(base_model, num_classes, dropout, freeze_backbone)

    def _replace_classifier(self):
        in_features = self.base_model.classifier[0].in_features
        self.base_model.classifier = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate),
            nn.Linear(256, self.num_classes)
        )


class MobileNetV3Model(TransferLearningModel):
    """MobileNetV3 transfer learning model."""

    def __init__(
        self,
        architecture: str = 'mobilenet_v3_large',
        num_classes: int = 7,
        pretrained: bool = True,
        dropout: float = 0.5,
        freeze_backbone: bool = False
    ):
        weights = 'DEFAULT' if pretrained else None

        if architecture == 'mobilenet_v3_large':
            base_model = models.mobilenet_v3_large(weights=weights)
        else:
            base_model = models.mobilenet_v3_small(weights=weights)

        super().__init__(base_model, num_classes, dropout, freeze_backbone)

    def _replace_classifier(self):
        in_features = self.base_model.classifier[0].in_features
        self.base_model.classifier = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.Hardswish(inplace=True),
            nn.Dropout(self.dropout_rate),
            nn.Linear(256, self.num_classes)
        )


MODEL_REGISTRY = {
    'resnet18': ResNetTransferModel,
    'resnet34': ResNetTransferModel,
    'resnet50': ResNetTransferModel,
    'resnet101': ResNetTransferModel,
    'resnet152': ResNetTransferModel,
    'efficientnet_b0': EfficientNetTransferModel,
    'efficientnet_b1': EfficientNetTransferModel,
    'efficientnet_b2': EfficientNetTransferModel,
    'efficientnet_b3': EfficientNetTransferModel,
    'efficientnet_b4': EfficientNetTransferModel,
    'densenet121': DenseNetTransferModel,
    'densenet169': DenseNetTransferModel,
    'densenet201': DenseNetTransferModel,
    'vgg11': VGGTransferModel,
    'vgg13': VGGTransferModel,
    'vgg16': VGGTransferModel,
    'vgg19': VGGTransferModel,
    'mobilenet_v3_large': MobileNetV3Model,
    'mobilenet_v3_small': MobileNetV3Model,
}


def get_transfer_model(
    architecture: str,
    num_classes: int = 7,
    pretrained: bool | str = True,
    dropout: float = 0.5,
    freeze_backbone: bool = False,
    **kwargs
) -> TransferLearningModel:
    """Get transfer learning model.

    Args:
        architecture: Model architecture name
        num_classes: Number of output classes
        pretrained: Enable pretrained weights or choose a named ResNet weights enum
        dropout: Dropout rate
        freeze_backbone: Freeze backbone weights
        **kwargs: Additional arguments

    Returns:
        Transfer learning model instance
    """
    if architecture not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown architecture: {architecture}. "
            f"Available: {list(MODEL_REGISTRY.keys())}"
        )

    model_class = MODEL_REGISTRY[architecture]
    if isinstance(pretrained, str) and model_class is not ResNetTransferModel:
        raise ValueError("Named ImageNet weights are currently supported for ResNet only.")
    return model_class(
        num_classes=num_classes,
        pretrained=pretrained,
        dropout=dropout,
        freeze_backbone=freeze_backbone,
        architecture=architecture,
        **kwargs
    )


def get_model_info(architecture: str) -> Dict[str, Any]:
    """Get information about a model architecture."""
    info = {
        'resnet50': {'params': '25.6M', 'depth': 50, 'year': 2015},
        'resnet101': {'params': '44.5M', 'depth': 101, 'year': 2015},
        'efficientnet_b0': {'params': '5.3M', 'depth': 0, 'year': 2019},
        'efficientnet_b1': {'params': '7.8M', 'depth': 1, 'year': 2019},
        'densenet121': {'params': '8M', 'depth': 121, 'year': 2017},
        'vgg16': {'params': '138M', 'depth': 16, 'year': 2014},
        'mobilenet_v3_large': {'params': '5.5M', 'depth': 0, 'year': 2019},
    }
    return info.get(architecture, {'params': 'Unknown', 'depth': 0, 'year': 0})
