"""Learning Rate Schedulers"""

from typing import Optional, Dict, Any
import torch
import torch.optim as optim


def get_scheduler(
    optimizer: optim.Optimizer,
    scheduler_name: str = 'reduce_on_plateau',
    **kwargs
) -> Optional[optim.lr_scheduler._LRScheduler]:
    """Get learning rate scheduler by name.

    Args:
        optimizer: Optimizer to schedule
        scheduler_name: Name of scheduler
        **kwargs: Additional scheduler-specific args

    Returns:
        Scheduler instance or None
    """
    scheduler_name = scheduler_name.lower()

    if scheduler_name == 'reduce_on_plateau' or scheduler_name == 'plateau':
        scheduler_kwargs = {
            'mode': kwargs.get('mode', 'min'),
            'factor': kwargs.get('factor', 0.5),
            'patience': kwargs.get('patience', 5),
            'min_lr': kwargs.get('min_lr', 1e-6),
            'verbose': kwargs.get('verbose', True),
        }
        try:
            return optim.lr_scheduler.ReduceLROnPlateau(optimizer, **scheduler_kwargs)
        except TypeError:
            scheduler_kwargs.pop('verbose', None)
            return optim.lr_scheduler.ReduceLROnPlateau(optimizer, **scheduler_kwargs)

    elif scheduler_name == 'step':
        return optim.lr_scheduler.StepLR(
            optimizer,
            step_size=kwargs.get('step_size', 10),
            gamma=kwargs.get('gamma', 0.1)
        )

    elif scheduler_name == 'multistep':
        return optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=kwargs.get('milestones', [30, 60, 90]),
            gamma=kwargs.get('gamma', 0.1)
        )

    elif scheduler_name == 'exponential':
        return optim.lr_scheduler.ExponentialLR(
            optimizer,
            gamma=kwargs.get('gamma', 0.95)
        )

    elif scheduler_name == 'cosine':
        return optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=kwargs.get('T_max', 50),
            eta_min=kwargs.get('eta_min', 1e-6)
        )

    elif scheduler_name == 'cosine_warmup':
        return CosineAnnealingWarmRestarts(
            optimizer,
            T_0=kwargs.get('T_0', 10),
            T_mult=kwargs.get('T_mult', 2),
            eta_min=kwargs.get('eta_min', 1e-6)
        )

    elif scheduler_name == 'cyclic':
        return optim.lr_scheduler.CyclicLR(
            optimizer,
            base_lr=kwargs.get('base_lr', 1e-5),
            max_lr=kwargs.get('max_lr', 1e-3),
            step_size_up=kwargs.get('step_size_up', 2000),
            mode=kwargs.get('mode', 'triangular')
        )

    elif scheduler_name == 'onecycle':
        return optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=kwargs.get('max_lr', 1e-3),
            total_steps=kwargs.get('total_steps', 10000),
            pct_start=kwargs.get('pct_start', 0.3)
        )

    elif scheduler_name == 'none' or scheduler_name == 'null':
        return None

    else:
        raise ValueError(f"Unknown scheduler: {scheduler_name}")


class CosineAnnealingWarmRestarts(optim.lr_scheduler._LRScheduler):
    """Cosine annealing with warm restarts."""

    def __init__(
        self,
        optimizer: optim.Optimizer,
        T_0: int = 10,
        T_mult: int = 2,
        eta_min: float = 1e-6,
        last_epoch: int = -1
    ):
        self.T_0 = T_0
        self.T_i = T_0
        self.T_mult = T_mult
        self.eta_min = eta_min
        self.t = 0
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        return [
            self.eta_min + (base_lr - self.eta_min) *
            (1 + torch.cos(torch.tensor(self.t * 3.14159 / self.T_i))) / 2
            for base_lr in self.base_lrs
        ]

    def step(self, epoch: Optional[int] = None):
        if epoch is None:
            epoch = self.last_epoch + 1
        self.last_epoch = epoch
        self.t = epoch

        if epoch != 0 and epoch % self.T_i == 0:
            self.T_i *= self.T_mult

        for param_group, lr in zip(self.optimizer.param_groups, self.get_lr()):
            param_group['lr'] = lr


class WarmupScheduler:
    """Learning rate warmup followed by main scheduler."""

    def __init__(
        self,
        optimizer: optim.Optimizer,
        warmup_epochs: int = 5,
        base_scheduler: Optional[optim.lr_scheduler._LRScheduler] = None,
        warmup_start_lr: float = 1e-6
    ):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.base_scheduler = base_scheduler
        self.warmup_start_lr = warmup_start_lr
        self.current_epoch = 0
        self.base_lrs = [pg['lr'] for pg in optimizer.param_groups]

    def step(self, epoch: Optional[int] = None):
        if epoch is not None:
            self.current_epoch = epoch
        else:
            self.current_epoch += 1

        if self.current_epoch < self.warmup_epochs:
            progress = self.current_epoch / self.warmup_epochs
            for i, param_group in enumerate(self.optimizer.param_groups):
                lr = self.warmup_start_lr + (self.base_lrs[i] - self.warmup_start_lr) * progress
                param_group['lr'] = lr
        elif self.base_scheduler is not None:
            self.base_scheduler.step()


def create_scheduler_from_config(
    optimizer: optim.Optimizer,
    config: Dict[str, Any]
) -> Optional[optim.lr_scheduler._LRScheduler]:
    """Create scheduler from configuration dict.

    Args:
        optimizer: Optimizer to schedule
        config: Configuration dictionary

    Returns:
        Scheduler instance
    """
    if 'scheduler' not in config or config['scheduler'] is None:
        return None

    return get_scheduler(
        optimizer=optimizer,
        scheduler_name=config.get('scheduler', 'reduce_on_plateau'),
        **config.get('scheduler_kwargs', {})
    )
