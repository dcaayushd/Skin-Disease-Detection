"""Export a trained checkpoint for deployment."""

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.custom_cnn import get_custom_model
from src.models.transfer_learning import get_transfer_model


def load_config(config_path: str) -> dict:
    with open(config_path, 'r') as handle:
        return yaml.safe_load(handle)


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


def load_model(model_path: str, config: dict, device: str) -> torch.nn.Module:
    """Load a checkpoint using checkpoint metadata when available."""
    checkpoint = torch.load(model_path, map_location=device)
    state_dict = checkpoint.get('model_state_dict', checkpoint) if isinstance(checkpoint, dict) else checkpoint
    architecture = checkpoint.get('architecture', config['model']['architecture']) if isinstance(checkpoint, dict) else config['model']['architecture']
    num_classes = checkpoint.get('num_classes', config['data']['num_classes']) if isinstance(checkpoint, dict) else config['data']['num_classes']

    if any(name in architecture for name in ['resnet', 'efficientnet', 'densenet', 'vgg', 'mobilenet']):
        model = get_transfer_model(architecture, num_classes=num_classes, pretrained=False)
    else:
        model = get_custom_model(architecture, num_classes=num_classes)

    model.load_state_dict(state_dict)
    model.architecture = architecture
    return model.to(device)


def export_torchscript(model, output_path: Path, image_size: tuple, device: str) -> None:
    """Export a traced TorchScript model."""
    model.eval()
    dummy_input = torch.randn(1, 3, image_size[0], image_size[1], device=device)
    traced = torch.jit.trace(model, dummy_input)
    traced.save(str(output_path))


def main(args) -> None:
    config = load_config(args.config)
    device = resolve_device(args.device if args.device else config.get('device', 'auto'))
    image_size = tuple(config['data']['image_size'])

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model = load_model(args.model, config=config, device=device)

    if args.format == 'torchscript':
        export_torchscript(model, output_path, image_size, device)
    else:
        raise ValueError(f"Unsupported export format: {args.format}")

    metadata = {
        'source_checkpoint': args.model,
        'export_path': str(output_path),
        'format': args.format,
        'architecture': getattr(model, 'architecture', config['model']['architecture']),
        'image_size': list(image_size),
        'classes': config['data']['classes'],
    }
    metadata_path = output_path.with_suffix(output_path.suffix + '.json')
    with open(metadata_path, 'w') as handle:
        json.dump(metadata, handle, indent=2)

    print(f"Exported {args.format} model to {output_path}")
    print(f"Wrote metadata to {metadata_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Export trained skin disease model')
    parser.add_argument('--model', required=True, help='Path to trained checkpoint')
    parser.add_argument('--config', default='configs/default.yaml', help='Path to config YAML')
    parser.add_argument('--output', default='models/exports/model.ts', help='Export output path')
    parser.add_argument('--format', choices=('torchscript',), default='torchscript', help='Export format')
    parser.add_argument('--device', default=None, help='Device to use: auto, cuda, mps, or cpu')
    main(parser.parse_args())
