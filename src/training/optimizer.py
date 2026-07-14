"""Optimizer Configurations"""

from typing import Dict, Any
import torch
import torch.nn as nn
import torch.optim as optim


def get_optimizer(
    model: nn.Module,
    optimizer_name: str = 'adam',
    learning_rate: float = 0.001,
    weight_decay: float = 0.0001,
    momentum: float = 0.9,
    head_lr_multiplier: float = 1.0,
    **kwargs
) -> optim.Optimizer:
    """Get optimizer by name.

    Args:
        model: Model to optimize
        optimizer_name: Name of optimizer
        learning_rate: Learning rate
        weight_decay: Weight decay
        momentum: Momentum (for SGD)
        **kwargs: Additional optimizer-specific args

    Returns:
        Optimizer instance
    """
    optimizer_name = optimizer_name.lower()

    parameters = model.parameters()
    if hasattr(model, 'base_model') and head_lr_multiplier != 1:
        base = model.base_model
        head = base.fc if hasattr(base, 'fc') else base.classifier
        head_params = set(head.parameters())
        parameters = [
            {'params': [p for p in model.parameters() if p not in head_params]},
            {'params': head.parameters(), 'lr': learning_rate * head_lr_multiplier},
        ]

    if optimizer_name == 'adam':
        return optim.Adam(
            parameters,
            lr=learning_rate,
            weight_decay=weight_decay
        )

    elif optimizer_name == 'adamw':
        return optim.AdamW(
            parameters,
            lr=learning_rate,
            weight_decay=weight_decay,
            **kwargs
        )

    elif optimizer_name == 'sgd':
        return optim.SGD(
            parameters,
            lr=learning_rate,
            momentum=momentum,
            weight_decay=weight_decay,
            **kwargs
        )

    elif optimizer_name == 'rmsprop':
        return optim.RMSprop(
            parameters,
            lr=learning_rate,
            weight_decay=weight_decay,
            momentum=momentum,
            **kwargs
        )

    elif optimizer_name == 'adagrad':
        return optim.Adagrad(
            parameters,
            lr=learning_rate,
            weight_decay=weight_decay,
            **kwargs
        )

    elif optimizer_name == 'adamax':
        return optim.Adamax(
            parameters,
            lr=learning_rate,
            weight_decay=weight_decay,
            **kwargs
        )

    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")


class AdamWWithWarmup:
    """AdamW optimizer with learning rate warmup."""

    def __init__(
        self,
        model: nn.Module,
        learning_rate: float = 0.001,
        weight_decay: float = 0.0001,
        warmup_epochs: int = 5,
        total_epochs: int = 50,
        min_lr: float = 1e-6
    ):
        self.base_lr = learning_rate
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr

        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

    def step(self, epoch: int):
        """Update learning rate with warmup."""
        if epoch < self.warmup_epochs:
            lr = self.base_lr * (epoch + 1) / self.warmup_epochs
        else:
            progress = (epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            lr = self.min_lr + (self.base_lr - self.min_lr) * (1 - progress)

        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

    def zero_grad(self):
        self.optimizer.zero_grad()

    def step_(self):
        self.optimizer.step()


def create_optimizer_from_config(
    model: nn.Module,
    config: Dict[str, Any]
) -> optim.Optimizer:
    """Create optimizer from configuration dict.

    Args:
        model: Model to optimize
        config: Configuration dictionary

    Returns:
        Optimizer instance
    """
    return get_optimizer(
        model=model,
        optimizer_name=config.get('optimizer', 'adam'),
        learning_rate=config.get('learning_rate', 0.001),
        weight_decay=config.get('weight_decay', 0.0001),
        momentum=config.get('momentum', 0.9),
        **config.get('kwargs', {})
    )


class LossWeights:
    """Helper to compute loss weights for class imbalance."""

    def __init__(self, class_counts: list, beta: float = 0.9999):
        self.class_counts = torch.tensor(class_counts, dtype=torch.float32)
        effective_num = 1.0 - torch.pow(beta, self.class_counts)
        weights = (1.0 - beta) / effective_num
        self.weights = weights / weights.sum() * len(class_counts)

    def get_weights(self) -> torch.Tensor:
        return self.weights