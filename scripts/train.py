"""Training Script for Skin Disease Detection"""

import os
import sys
import argparse
import random
import numpy as np
import yaml
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.loader import create_data_loaders
from src.models.custom_cnn import get_custom_model
from src.models.transfer_learning import get_transfer_model
from src.training.optimizer import get_optimizer
from src.training.scheduler import get_scheduler
from src.training.trainer import Trainer
from src.training.callbacks import get_callbacks


def set_seed(seed: int = 42):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def create_model(config: dict, device: str):
    """Create model based on config."""
    model_type = config['model']['architecture'].lower()

    if model_type in ['resnet18', 'resnet34', 'resnet50', 'resnet101',
                      'efficientnet_b0', 'densenet121', 'vgg16',
                      'mobilenet_v3_large']:
        model = get_transfer_model(
            architecture=model_type,
            num_classes=config['data']['num_classes'],
            pretrained=config['model'].get('pretrained', True),
            dropout=config['model'].get('dropout', 0.5)
        )
    else:
        model = get_custom_model(
            architecture=model_type,
            num_classes=config['data']['num_classes'],
            dropout=config['model'].get('dropout', 0.5)
        )

    model.architecture = model_type
    model.class_names = config['data']['classes']
    model.image_size = tuple(config['data']['image_size'])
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
    config = load_config(args.config)

    if args.seed:
        set_seed(args.seed)
    else:
        set_seed(config.get('project', {}).get('seed', 42))

    device = resolve_device(args.device if args.device else config.get('device', 'auto'))

    print(f"Using device: {device}")
    print(f"Model: {config['model']['architecture']}")

    print("Loading data...")
    train_loader, val_loader, test_loader = create_data_loaders(
        data_dir=args.data_dir if args.data_dir else config['paths']['data_dir'],
        batch_size=config['training']['batch_size'],
        image_size=tuple(config['data']['image_size']),
        num_workers=config.get('num_workers', 4),
        augmentation_config=config.get('augmentation'),
        class_names=config['data']['classes'],
        seed=config.get('project', {}).get('seed', 42),
    )

    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")

    print("Creating model...")
    model = create_model(config, device)
    print(f"Parameters: {model.get_num_parameters():,}")

    print("Setting up training...")
    class_weights = config.get('class_weights')
    if class_weights is not None:
        class_weights = torch.tensor(class_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = get_optimizer(
        model=model,
        optimizer_name=config['training']['optimizer'],
        learning_rate=config['training']['learning_rate'],
        weight_decay=config['training'].get('weight_decay', 0.0001)
    )

    scheduler = get_scheduler(
        optimizer=optimizer,
        scheduler_name=config['training'].get('scheduler', {}).get('name', 'reduce_on_plateau'),
        **config['training'].get('scheduler', {})
    )

    log_dir = args.log_dir if args.log_dir else config['paths']['log_dir']
    checkpoint_dir = args.checkpoint_dir if args.checkpoint_dir else 'models/checkpoints'

    callbacks = get_callbacks(
        config=config['training'],
        log_dir=log_dir,
        checkpoint_dir=checkpoint_dir
    )

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        callbacks=callbacks,
        log_dir=log_dir,
        checkpoint_dir=checkpoint_dir,
        use_tensorboard=config['training'].get('use_tensorboard', True)
    )

    print(f"\nTraining for {config['training']['epochs']} epochs...")
    history = trainer.train(
        epochs=config['training']['epochs'],
        gradient_clip=config['training'].get('gradient_clip_norm')
    )

    print("\nTraining completed!")
    print(f"Best validation accuracy: {trainer.best_val_acc:.2f}%")
    print(f"Model saved to: {checkpoint_dir}/best_model.pth")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train Skin Disease Detection Model')

    parser.add_argument('--config', type=str, default='configs/default.yaml',
                        help='Path to config file')
    parser.add_argument('--data_dir', type=str, default=None,
                        help='Data directory (overrides config)')
    parser.add_argument('--log_dir', type=str, default=None,
                        help='Log directory (overrides config)')
    parser.add_argument('--checkpoint_dir', type=str, default=None,
                        help='Checkpoint directory')
    parser.add_argument('--device', type=str, default=None,
                        help='Device (cuda/cpu)')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed')

    args = parser.parse_args()
    main(args)
