"""Prediction Interface for Skin Disease Detection"""

import os
from pathlib import Path
from typing import Union, List, Dict, Any, Optional
import json

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import numpy as np

from ..data.transforms import get_transforms


class SkinDiseasePredictor:
    """Main prediction interface for skin disease classification."""

    CLASS_NAMES = [
        'melanoma',
        'melanocytic_nevus',
        'basal_cell_carcinoma',
        'actinic_keratosis',
        'benign_keratosis',
        'dermatofibroma',
        'vascular_lesion'
    ]

    def __init__(
        self,
        model_path: str,
        device: str = 'auto',
        model_type: str = 'resnet50',
        num_classes: int = 7,
        image_size: tuple = (224, 224),
        threshold: float = 0.5,
        class_names: Optional[List[str]] = None
    ):
        """Initialize predictor.

        Args:
            model_path: Path to model checkpoint
            device: Device to use
            model_type: Type of model architecture
            num_classes: Number of classes
            image_size: Input image size
            threshold: Confidence threshold for predictions
        """
        self.device = self._resolve_device(device)
        self.num_classes = num_classes
        self.image_size = image_size
        self.threshold = threshold
        self.class_names = class_names or self.CLASS_NAMES
        self.model_path = str(model_path)

        self.model = self._load_model(model_path, model_type, num_classes)
        self.transform = get_transforms(image_size=self.image_size, mode='test')

        self.model.eval()

    @staticmethod
    def _resolve_device(device: Optional[str]) -> str:
        """Resolve auto/cuda/mps/cpu device values."""
        if device in (None, 'auto'):
            if torch.cuda.is_available():
                return 'cuda'
            if getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available():
                return 'mps'
            return 'cpu'
        if device == 'cuda' and not torch.cuda.is_available():
            return 'cpu'
        if device == 'mps' and not (getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available()):
            return 'cpu'
        return device

    def _load_model(self, model_path: str, model_type: str, num_classes: int) -> nn.Module:
        """Load model from checkpoint."""
        from ..models.custom_cnn import get_custom_model
        from ..models.transfer_learning import get_transfer_model

        checkpoint = torch.load(model_path, map_location=self.device)
        if isinstance(checkpoint, dict):
            model_type = checkpoint.get('architecture', model_type)
            num_classes = checkpoint.get('num_classes') or num_classes
            self.num_classes = int(num_classes)
            self.class_names = checkpoint.get('class_names') or self.class_names
            self.image_size = tuple(checkpoint.get('image_size') or self.image_size)

        if 'resnet' in model_type or 'efficientnet' in model_type or 'densenet' in model_type or 'vgg' in model_type or 'mobilenet' in model_type:
            model = get_transfer_model(model_type, num_classes=num_classes, pretrained=False)
        else:
            model = get_custom_model(model_type, num_classes=num_classes)

        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)

        model.architecture = model_type
        return model.to(self.device)

    def predict(self, image_path: Union[str, Path]) -> Dict[str, Any]:
        """Predict on a single image.

        Args:
            image_path: Path to image file

        Returns:
            Dictionary with prediction results
        """
        image = self._load_image(image_path)
        tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            output = self.model(tensor)
            probs = F.softmax(output, dim=1)
            confidence, predicted_class = torch.max(probs, dim=1)

        return self._format_prediction(
            predicted_class.item(),
            confidence.item(),
            probs[0].cpu().numpy()
        )

    def predict_batch(self, image_paths: List[Union[str, Path]]) -> List[Dict[str, Any]]:
        """Predict on a batch of images.

        Args:
            image_paths: List of image paths

        Returns:
            List of prediction dictionaries
        """
        results = []

        for image_path in image_paths:
            result = self.predict(image_path)
            results.append(result)

        return results

    def predict_from_pil(self, image: Image.Image) -> Dict[str, Any]:
        """Predict from a PIL Image.

        Args:
            image: PIL Image

        Returns:
            Dictionary with prediction results
        """
        tensor = self.transform(image.convert('RGB')).unsqueeze(0).to(self.device)

        with torch.no_grad():
            output = self.model(tensor)
            probs = F.softmax(output, dim=1)
            confidence, predicted_class = torch.max(probs, dim=1)

        return self._format_prediction(
            predicted_class.item(),
            confidence.item(),
            probs[0].cpu().numpy()
        )

    def predict_from_tensor(self, tensor: torch.Tensor) -> Dict[str, Any]:
        """Predict from a pre-processed tensor.

        Args:
            tensor: Pre-processed image tensor (C, H, W) or (B, C, H, W)

        Returns:
            Dictionary with prediction results
        """
        if tensor.dim() == 3:
            tensor = tensor.unsqueeze(0)

        tensor = tensor.to(self.device)

        with torch.no_grad():
            output = self.model(tensor)
            probs = F.softmax(output, dim=1)
            confidence, predicted_class = torch.max(probs, dim=1)

        return self._format_prediction(
            predicted_class.item(),
            confidence.item(),
            probs[0].cpu().numpy()
        )

    def _load_image(self, image_path: Union[str, Path]) -> Image.Image:
        """Load and validate image."""
        path = Path(image_path)

        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")

        image = Image.open(path).convert('RGB')
        return image

    def _format_prediction(
        self,
        class_idx: int,
        confidence: float,
        probabilities: np.ndarray
    ) -> Dict[str, Any]:
        """Format prediction results."""
        return {
            'class': self.class_names[class_idx],
            'class_id': int(class_idx),
            'confidence': float(confidence),
            'probability': float(probabilities[class_idx]),
            'probabilities': {
                name: float(prob)
                for name, prob in zip(self.class_names, probabilities)
            },
            'threshold_met': confidence >= self.threshold
        }

    def get_top_k_predictions(
        self,
        image_path: Union[str, Path],
        k: int = 3
    ) -> List[Dict[str, Any]]:
        """Get top-k predictions.

        Args:
            image_path: Path to image
            k: Number of top predictions

        Returns:
            List of top-k predictions
        """
        image = self._load_image(image_path)
        tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            output = self.model(tensor)
            probs = F.softmax(output, dim=1)

        probs_array = probs[0].cpu().numpy()
        top_k_indices = np.argsort(probs_array)[::-1][:k]

        results = []
        for idx in top_k_indices:
            results.append({
                'class': self.class_names[idx],
                'class_id': int(idx),
                'confidence': float(probs_array[idx])
            })

        return results

    def get_top_k_predictions_from_pil(
        self,
        image: Image.Image,
        k: int = 3
    ) -> List[Dict[str, Any]]:
        """Get top-k predictions from a PIL Image."""
        tensor = self.transform(image.convert('RGB')).unsqueeze(0).to(self.device)

        with torch.no_grad():
            output = self.model(tensor)
            probs = F.softmax(output, dim=1)

        probs_array = probs[0].cpu().numpy()
        top_k_indices = np.argsort(probs_array)[::-1][:k]

        return [
            {
                'class': self.class_names[idx],
                'class_id': int(idx),
                'confidence': float(probs_array[idx])
            }
            for idx in top_k_indices
        ]

    def set_threshold(self, threshold: float):
        """Update confidence threshold."""
        self.threshold = threshold

    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        return {
            'model_path': self.model_path,
            'num_classes': self.num_classes,
            'image_size': self.image_size,
            'classes': self.class_names,
            'device': self.device
        }

    def __repr__(self):
        return f"SkinDiseasePredictor(device={self.device}, num_classes={self.num_classes})"


class BatchPredictor:
    """Efficient batch prediction processor."""

    def __init__(
        self,
        predictor: SkinDiseasePredictor,
        batch_size: int = 32
    ):
        self.predictor = predictor
        self.batch_size = batch_size

    def predict_directory(
        self,
        directory: Union[str, Path],
        extensions: tuple = ('.jpg', '.jpeg', '.png', '.bmp')
    ) -> Dict[str, Dict[str, Any]]:
        """Predict on all images in a directory.

        Args:
            directory: Path to directory
            extensions: Image file extensions to process

        Returns:
            Dictionary mapping filenames to predictions
        """
        dir_path = Path(directory)
        image_paths = []
        for ext in extensions:
            image_paths.extend(dir_path.glob(f'*{ext}'))
            image_paths.extend(dir_path.glob(f'*{ext.upper()}'))

        results = {}
        for path in image_paths:
            try:
                result = self.predictor.predict(path)
                results[path.name] = result
            except Exception as e:
                results[path.name] = {'error': str(e)}

        return results

    def save_predictions(
        self,
        results: Dict[str, Dict[str, Any]],
        output_path: str
    ):
        """Save predictions to JSON."""
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)


def load_predictor_from_config(
    config_path: str,
    model_path: str,
    device: str = 'auto'
) -> SkinDiseasePredictor:
    """Load predictor from config file.

    Args:
        config_path: Path to config YAML
        model_path: Path to model checkpoint
        device: Device to use

    Returns:
        SkinDiseasePredictor instance
    """
    import yaml

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    return SkinDiseasePredictor(
        model_path=model_path,
        device=device,
        model_type=config['model']['architecture'],
        num_classes=config['data']['num_classes'],
        image_size=tuple(config['data']['image_size']),
        class_names=config['data'].get('classes')
    )
