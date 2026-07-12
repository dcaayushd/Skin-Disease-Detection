"""Evaluation Script for Skin Disease Detection"""

import os
import sys
import argparse
import yaml
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.loader import create_data_loaders
from src.models.custom_cnn import get_custom_model
from src.models.transfer_learning import get_transfer_model
from src.evaluation.evaluator import ModelEvaluator


def load_model(model_path: str, num_classes: int, device: str) -> nn.Module:
    """Load model from checkpoint."""
    checkpoint = torch.load(model_path, map_location=device)

    if 'model_state_dict' in checkpoint:
        model_dict = checkpoint['model_state_dict']
    else:
        model_dict = checkpoint

    architecture = checkpoint.get('architecture', 'resnet50') if isinstance(checkpoint, dict) else 'resnet50'
    num_classes = checkpoint.get('num_classes', num_classes) if isinstance(checkpoint, dict) else num_classes

    if any(name in architecture for name in ['resnet', 'efficientnet', 'densenet', 'vgg', 'mobilenet']):
        model = get_transfer_model(architecture, num_classes=num_classes, pretrained=False)
    else:
        model = get_custom_model(architecture, num_classes=num_classes)

    model.load_state_dict(model_dict)
    model.architecture = architecture
    return model.to(device)


def resolve_device(device: str) -> str:
    """Resolve auto/cuda/mps/cpu device values."""
    if device in (None, 'auto'):
        if torch.cuda.is_available():
            return 'cuda'
        if getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available():
            return 'mps'
        return 'cpu'
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        return 'cpu'
    if device == 'mps' and not (getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available()):
        print("MPS not available, using CPU")
        return 'cpu'
    return device


def main(args):
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    device = resolve_device(args.device if args.device else config.get('device', 'auto'))
    print(f"Using device: {device}")

    print("Loading test data...")
    _, _, test_loader = create_data_loaders(
        data_dir=args.data_dir if args.data_dir else config['paths']['data_dir'],
        batch_size=args.batch_size,
        image_size=tuple(config['data']['image_size']),
        num_workers=config.get('num_workers', 4),
        class_names=config['data']['classes'],
    )

    print(f"Test samples: {len(test_loader.dataset)}")

    print(f"Loading model from {args.model}...")
    model = load_model(
        args.model,
        num_classes=config['data']['num_classes'],
        device=device
    )

    print("Evaluating model...")
    evaluator = ModelEvaluator(
        model=model,
        device=device,
        class_names=config['data']['classes']
    )

    results = evaluator.evaluate(test_loader, return_predictions=True)
    evaluator.print_results(results)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    evaluator.save_results(results, output_dir / 'evaluation_results.json')

    print("\nGenerating visualizations...")
    from src.evaluation.visualization import (
        plot_confusion_matrix,
        plot_roc_curves,
        plot_precision_recall
    )

    cm = np.array(results['confusion_matrix'])
    plot_confusion_matrix(cm, config['data']['classes'], save_path=str(output_dir / 'confusion_matrix.png'))

    y_true = np.array(results['labels'])
    y_proba = np.array(results['probabilities'])

    plot_roc_curves(
        y_true, y_proba, config['data']['classes'],
        save_path=str(output_dir / 'roc_curves.png')
    )

    plot_precision_recall(
        y_true, y_proba, config['data']['classes'],
        save_path=str(output_dir / 'precision_recall.png')
    )

    print(f"\nResults saved to {output_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate Skin Disease Detection Model')

    parser.add_argument('--model', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--data_dir', type=str, default=None,
                        help='Data directory')
    parser.add_argument('--config', type=str, default='configs/default.yaml',
                        help='Path to config file')
    parser.add_argument('--output_dir', type=str, default='output/evaluation',
                        help='Output directory')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--device', type=str, default=None,
                        help='Device (cuda/cpu)')

    args = parser.parse_args()
    main(args)
