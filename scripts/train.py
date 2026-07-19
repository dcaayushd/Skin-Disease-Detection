"""Training Script for Skin Disease Detection"""

import os
import sys
import argparse
import random
from pathlib import Path
import numpy as np
import yaml
from collections import Counter

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.loader import create_data_loaders, split_signature
from src.models.runtime import build_model, resolve_device
from src.data.transforms import IMAGENET_MEAN, IMAGENET_STD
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


def create_model(config: dict, device: str, init_from=None):
    """Create model based on config."""
    data = config['data']
    settings = config['model']
    if (
        len(set(data['classes'])) != data['num_classes']
        or len(data['classes']) != data['num_classes']
    ):
        raise ValueError("Expected one unique class name for each output.")
    pretrained = settings.get('pretrained', True) if init_from is None else False
    model = build_model(
        settings['architecture'],
        data['num_classes'],
        pretrained=pretrained,
        dropout=settings.get('dropout', 0.5),
    )
    model.class_names = data['classes']
    model.image_size = tuple(data['image_size'])
    model.mean = data.get('mean', IMAGENET_MEAN)
    model.std = data.get('std', IMAGENET_STD)
    model.seed = config.get('project', {}).get('seed', 42)
    if init_from is not None:
        checkpoint = torch.load(init_from, map_location="cpu", weights_only=True)
        for field in ("architecture", "class_names", "mean", "std"):
            if checkpoint.get(field) != getattr(model, field):
                raise ValueError(f"Cannot fine-tune with a different {field}.")
        # Start a fresh optimizer, schedule and calibration for this training stage.
        model.load_state_dict(checkpoint["model_state_dict"])
        model.initial_epoch = (checkpoint.get("initial_epoch") or 0) + checkpoint["epoch"] + 1
    if settings.get("freeze_blocks"):
        if not hasattr(model, "freeze_early_blocks"):
            raise ValueError("freeze_blocks requires a ResNet architecture.")
        model.freeze_early_blocks(settings["freeze_blocks"])
    return model.to(device)


def training_weights(dataset, strategy, *, labels=None):
    """Use only training fold labels. No disk reads or augmentation here."""
    counts = Counter(labels if labels is not None else (label for _, label in dataset.samples))
    frequencies = torch.tensor(
        [counts[i] for i in range(len(dataset.class_names))], dtype=torch.float
    )
    if (frequencies == 0).any():
        raise ValueError("Every configured class needs training examples.")
    if strategy is None or strategy == 'none':
        return None
    if strategy == 'sqrt_inverse':
        weights = frequencies.rsqrt()
    elif strategy == 'inverse':
        weights = frequencies.reciprocal()
    elif isinstance(strategy, dict):
        exponent = strategy.get("inverse_power")
        if type(exponent) not in (int, float) or not 0 <= exponent <= 1:
            raise ValueError("inverse_power must be between zero and one.")
        weights = frequencies.pow(-exponent)
    else:
        weights = torch.as_tensor(strategy, dtype=torch.float)
        if (
            weights.shape != frequencies.shape
            or not torch.isfinite(weights).all()
            or (weights <= 0).any()
        ):
            raise ValueError("Expected a finite positive weight for each class.")
    return weights / weights.mean()


def main(args):
    config = load_config(args.config)
    resume = getattr(args, "resume", False)
    init_from = getattr(args, "init_from", None) or config["training"].get("init_from")
    if resume:
        # Resume the current stage without reloading its original starting weights.
        init_from = None
        config["model"]["pretrained"] = False
    log_dir = args.log_dir or config['paths']['log_dir']
    checkpoint_dir = args.checkpoint_dir or os.path.join(
        config['paths'].get('model_dir', 'models'), 'checkpoints'
    )
    if init_from and Path(init_from).resolve().parent == Path(checkpoint_dir).resolve():
        raise ValueError("Choose a separate --checkpoint_dir for fine-tuning.")
    if resume and not (Path(checkpoint_dir) / "last.pth").is_file():
        raise FileNotFoundError(f"Missing {checkpoint_dir}/last.pth for --resume.")

    if args.seed is not None:
        config.setdefault('project', {})['seed'] = args.seed
    seed = config.get('project', {}).get('seed', 42)
    set_seed(seed)

    device = resolve_device(args.device if args.device else config.get('device', 'auto'))

    print(f"Using device: {device}")
    print(f"Model: {config['model']['architecture']}")

    print("Loading data...")
    train_loader, val_loader, _ = create_data_loaders(
        data_dir=args.data_dir if args.data_dir else config['paths']['data_dir'],
        batch_size=config['training']['batch_size'],
        image_size=tuple(config['data']['image_size']),
        num_workers=args.workers if args.workers is not None else config.get('num_workers', 0),
        augmentation_config=config.get('augmentation'),
        class_names=config['data']['classes'],
        seed=seed,
        persistent_workers=True,
        one_view_per_lesion=config['training'].get('one_view_per_lesion', False),
        mean=config['data'].get('mean', IMAGENET_MEAN),
        std=config['data'].get('std', IMAGENET_STD),
    )

    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Samples per epoch: {len(train_loader.sampler)}")
    print(f"Val samples: {len(val_loader.dataset)}")

    print("Creating model...")
    model = create_model(config, device, init_from)
    model.split_signature = split_signature(train_loader.dataset, val_loader.dataset)
    print(f"Parameters: {model.get_num_parameters():,}")

    print("Setting up training...")
    settings = config['training']
    weight_strategy = config.get("class_weights", settings.get("class_weights"))
    weights = training_weights(
        train_loader.dataset,
        weight_strategy,
        labels=getattr(train_loader.sampler, "labels", None),
    )
    criterion = nn.CrossEntropyLoss(weight=weights).to(device)
    optimizer = get_optimizer(
        model=model,
        optimizer_name=settings['optimizer'],
        learning_rate=settings['learning_rate'],
        weight_decay=settings.get('weight_decay', 0.0001),
        head_lr_multiplier=settings.get('head_lr_multiplier', 1.0),
    )

    scheduler_options = dict(settings.get('scheduler', {}))
    scheduler_name = scheduler_options.pop('name', 'reduce_on_plateau')
    if scheduler_name.lower() == 'onecycle':
        scheduler_options.setdefault('total_steps', settings['epochs'] * len(train_loader))
        scheduler_options.setdefault('max_lr', [group["lr"] for group in optimizer.param_groups])
    scheduler = get_scheduler(optimizer, scheduler_name, **scheduler_options)

    callbacks = get_callbacks(
        config=config['training'], log_dir=log_dir, checkpoint_dir=checkpoint_dir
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
        use_tensorboard=config['training'].get('use_tensorboard', True),
    )
    trainer.run_settings = {
        "training": {
            key: value
            for key, value in settings.items()
            if key not in ("init_from", "epochs", "use_tensorboard")
        },
        "augmentation": config.get("augmentation"),
        "dropout": model.dropout_rate,
        "freeze_blocks": config["model"].get("freeze_blocks", 0),
        "samples": len(train_loader.sampler),
        "validation_images": len(val_loader.dataset),
    }
    if "class_weights" in config:
        trainer.run_settings["training"]["class_weights"] = weight_strategy
    if resume:
        trainer.load_checkpoint(Path(checkpoint_dir) / "last.pth")
        if trainer.current_epoch >= settings["epochs"]:
            print(f"Already completed {trainer.current_epoch} epochs.")
            return

    print(f"\nStarting epoch {trainer.current_epoch + 1} of {settings['epochs']}...")
    trainer.train(
        epochs=config['training']['epochs'],
        start_epoch=trainer.current_epoch,
        gradient_clip=config['training'].get('gradient_clip_norm'),
    )

    print("\nTraining completed!")
    print(f"Best validation macro F1: {trainer.best_f1:.4f} (accuracy {trainer.best_val_acc:.2f}%)")
    print(f"Model saved to: {checkpoint_dir}/best_model.pth")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train Skin Disease Detection Model')

    parser.add_argument(
        '--config', type=str, default='configs/default.yaml', help='Path to config file'
    )
    parser.add_argument(
        '--data_dir', type=str, default=None, help='Data directory (overrides config)'
    )
    parser.add_argument(
        '--log_dir', type=str, default=None, help='Log directory (overrides config)'
    )
    parser.add_argument('--checkpoint_dir', type=str, default=None, help='Checkpoint directory')
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument('--init-from', help='Fine-tune saved weights with a fresh optimizer')
    stage.add_argument(
        '--resume',
        action='store_true',
        help='Resume from last.pth in the configured checkpoint directory',
    )
    parser.add_argument(
        '--workers',
        type=int,
        default=None,
        help='Data loading workers, zero for in-process loading',
    )
    parser.add_argument('--device', type=str, default=None, help='Device (cuda/cpu)')
    parser.add_argument('--seed', type=int, default=None, help='Random seed')

    args = parser.parse_args()
    main(args)
