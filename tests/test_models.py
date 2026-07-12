"""Unit tests for Models module"""

import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.base import BaseModel, count_parameters, model_size_mb
from src.models.custom_cnn import CustomCNN, DeepSkinCNN, LightweightCNN, get_custom_model
from src.models.transfer_learning import get_transfer_model, MODEL_REGISTRY
from src.models.ensemble import EnsembleModel, MetaLearnerEnsemble, StackingEnsemble


class TestBaseModel(unittest.TestCase):
    """Test BaseModel class."""

    def test_get_num_parameters(self):
        """Test parameter counting."""
        model = CustomCNN(num_classes=7)
        num_params = model.get_num_parameters()
        self.assertGreater(num_params, 0)

    def test_get_trainable_parameters(self):
        """Test trainable parameter counting."""
        model = CustomCNN(num_classes=7)
        num_params = model.get_trainable_parameters()
        self.assertGreater(num_params, 0)

    def test_freeze_backbone(self):
        """Test backbone freezing."""
        model = CustomCNN(num_classes=7)
        model.freeze_backbone()

    def test_summary(self):
        """Test model summary."""
        model = CustomCNN(num_classes=7)
        summary = model.summary()

        self.assertIn('num_classes', summary)
        self.assertIn('total_params', summary)
        self.assertIn('trainable_params', summary)
        self.assertEqual(summary['num_classes'], 7)


class TestCustomCNN(unittest.TestCase):
    """Test Custom CNN models."""

    def setUp(self):
        self.num_classes = 7
        self.input_shape = (1, 3, 224, 224)

    def test_custom_cnn_forward(self):
        """Test CustomCNN forward pass."""
        model = CustomCNN(num_classes=self.num_classes)
        model.eval()
        x = torch.randn(*self.input_shape)

        output = model(x)
        self.assertEqual(output.shape, (1, self.num_classes))

    def test_custom_cnn_output_range(self):
        """Test output is valid logits."""
        model = CustomCNN(num_classes=self.num_classes)
        model.eval()
        x = torch.randn(*self.input_shape)

        output = model(x)
        self.assertFalse(torch.isnan(output).any())
        self.assertFalse(torch.isinf(output).any())

    def test_deep_skin_cnn(self):
        """Test DeepSkinCNN."""
        model = DeepSkinCNN(num_classes=self.num_classes)
        model.eval()
        x = torch.randn(*self.input_shape)

        output = model(x)
        self.assertEqual(output.shape, (1, self.num_classes))

    def test_lightweight_cnn(self):
        """Test LightweightCNN."""
        model = LightweightCNN(num_classes=self.num_classes)
        model.eval()
        x = torch.randn(*self.input_shape)

        output = model(x)
        self.assertEqual(output.shape, (1, self.num_classes))

    def test_get_custom_model(self):
        """Test get_custom_model factory."""
        model = get_custom_model('custom_cnn', num_classes=self.num_classes)
        self.assertIsInstance(model, CustomCNN)

    def test_invalid_architecture(self):
        """Test invalid architecture raises error."""
        with self.assertRaises(ValueError):
            get_custom_model('invalid_model', num_classes=7)


class TestTransferLearning(unittest.TestCase):
    """Test transfer learning models."""

    def setUp(self):
        self.num_classes = 7

    def test_resnet50(self):
        """Test ResNet50 model."""
        model = get_transfer_model('resnet50', num_classes=self.num_classes, pretrained=False)
        model.eval()
        x = torch.randn(1, 3, 224, 224)

        output = model(x)
        self.assertEqual(output.shape, (1, self.num_classes))

    def test_efficientnet_b0(self):
        """Test EfficientNet-B0 model."""
        model = get_transfer_model('efficientnet_b0', num_classes=self.num_classes, pretrained=False)
        model.eval()
        x = torch.randn(1, 3, 224, 224)

        output = model(x)
        self.assertEqual(output.shape, (1, self.num_classes))

    def test_densenet121(self):
        """Test DenseNet121 model."""
        model = get_transfer_model('densenet121', num_classes=self.num_classes, pretrained=False)
        model.eval()
        x = torch.randn(1, 3, 224, 224)

        output = model(x)
        self.assertEqual(output.shape, (1, self.num_classes))

    def test_mobilenet_v3(self):
        """Test MobileNetV3 model."""
        model = get_transfer_model('mobilenet_v3_large', num_classes=self.num_classes, pretrained=False)
        model.eval()
        x = torch.randn(1, 3, 224, 224)

        output = model(x)
        self.assertEqual(output.shape, (1, self.num_classes))

    def test_invalid_model(self):
        """Test invalid model raises error."""
        with self.assertRaises(ValueError):
            get_transfer_model('invalid_model', num_classes=7)

    def test_model_registry(self):
        """Test model registry contains expected models."""
        self.assertIn('resnet50', MODEL_REGISTRY)
        self.assertIn('efficientnet_b0', MODEL_REGISTRY)
        self.assertIn('densenet121', MODEL_REGISTRY)


class TestEnsemble(unittest.TestCase):
    """Test ensemble models."""

    def setUp(self):
        self.num_classes = 7

    def test_ensemble_model_forward(self):
        """Test EnsembleModel forward pass."""
        models = [
            CustomCNN(num_classes=self.num_classes),
            CustomCNN(num_classes=self.num_classes)
        ]

        ensemble = EnsembleModel(models, strategy='weighted')
        x = torch.randn(2, 3, 224, 224)

        output = ensemble(x)
        self.assertEqual(output.shape, (2, self.num_classes))

    def test_ensemble_average_strategy(self):
        """Test ensemble averaging strategy."""
        models = [CustomCNN(num_classes=self.num_classes) for _ in range(3)]
        ensemble = EnsembleModel(models, strategy='averaging')
        x = torch.randn(1, 3, 224, 224)

        output = ensemble(x)
        self.assertEqual(output.shape, (1, self.num_classes))

    def test_ensemble_weights(self):
        """Test ensemble with custom weights."""
        models = [CustomCNN(num_classes=self.num_classes) for _ in range(2)]
        ensemble = EnsembleModel(models, strategy='weighted', weights=[2.0, 1.0])

        self.assertEqual(len(ensemble.weights), 2)

    def test_predict_proba(self):
        """Test predict_proba method."""
        models = [CustomCNN(num_classes=self.num_classes)]
        ensemble = EnsembleModel(models)
        x = torch.randn(2, 3, 224, 224)

        probs = ensemble.predict_proba(x)
        self.assertTrue(torch.all(probs >= 0))
        self.assertTrue(torch.all(probs <= 1))

    def test_stacking_ensemble(self):
        """Test StackingEnsemble."""
        base_models = [
            CustomCNN(num_classes=self.num_classes),
            CustomCNN(num_classes=self.num_classes)
        ]

        stacking = StackingEnsemble(base_models, num_classes=self.num_classes)
        x = torch.randn(2, 3, 224, 224)

        output = stacking(x)
        self.assertEqual(output.shape, (2, self.num_classes))


class TestModelUtilities(unittest.TestCase):
    """Test model utility functions."""

    def test_count_parameters(self):
        """Test count_parameters function."""
        model = CustomCNN(num_classes=7)
        total = count_parameters(model)
        trainable = count_parameters(model, trainable_only=True)

        self.assertGreater(total, 0)
        self.assertEqual(total, trainable)

    def test_model_size_mb(self):
        """Test model size calculation."""
        model = CustomCNN(num_classes=7)
        size = model_size_mb(model)

        self.assertGreater(size, 0)
        self.assertIsInstance(size, float)


if __name__ == '__main__':
    unittest.main()
