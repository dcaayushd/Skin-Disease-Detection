"""Export a trained checkpoint for deployment."""

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.runtime import load_checkpoint, resolve_device
from src.models.views import EnsembleLogits


def load_config(config_path: str) -> dict:
    with open(config_path, 'r') as handle:
        return yaml.safe_load(handle)


def export_torchscript(model, output_path: Path, image_size: tuple, device: str) -> None:
    """Export a traced TorchScript model."""
    model.eval()
    dummy_input = torch.randn(1, 3, image_size[0], image_size[1], device=device)
    traced = torch.jit.trace(EnsembleLogits(model).eval() if model.tta else model, dummy_input)
    traced.save(str(output_path))


def main(args) -> None:
    config = load_config(args.config)
    device = resolve_device(args.device if args.device else config.get('device', 'auto'))

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model = load_checkpoint(args.model, config=config, device=device)
    image_size = model.image_size

    if args.format == 'torchscript':
        export_torchscript(model, output_path, image_size, device)
    else:
        raise ValueError(f"Unsupported export format: {args.format}")

    metadata = {
        'source_checkpoint': args.model,
        'export_path': str(output_path),
        'format': args.format,
        'architecture': getattr(model, 'architecture', config['model']['architecture']),
        'members': getattr(model, 'members', None),
        'image_size': list(image_size),
        'classes': model.class_names,
        'mean': model.mean,
        'std': model.std,
        'temperature': model.temperature,
        'review_policy': model.review_policy,
        'tta': model.tta,
        'output': 'logits',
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
    parser.add_argument(
        '--format', choices=('torchscript',), default='torchscript', help='Export format'
    )
    parser.add_argument('--device', default=None, help='Device to use: auto, cuda, mps, or cpu')
    main(parser.parse_args())
