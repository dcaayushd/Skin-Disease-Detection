"""Training Callbacks"""

import os
from pathlib import Path
from typing import Dict, Any, List, Optional
import json
import csv

import torch
import torch.nn as nn


class Callback:
    """Base callback class."""

    def on_epoch_start(self, epoch: int):
        pass

    def on_epoch_end(self, epoch: int, logs: Dict[str, Any]):
        pass

    def on_batch_start(self, batch: int):
        pass

    def on_batch_end(self, batch: int, logs: Dict[str, Any]):
        pass

    def on_train_start(self):
        pass

    def on_train_end(self):
        pass


class EarlyStopping(Callback):
    """Early stopping to stop training when validation loss doesn't improve."""

    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.001,
        monitor: str = 'val_loss',
        mode: str = 'min'
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.monitor = monitor
        self.mode = mode

        self.best_value = None
        self.counter = 0
        self.should_stop_training = False

    def on_epoch_end(self, epoch: int, logs: Dict[str, Any]):
        current_value = logs.get(self.monitor)

        if current_value is None:
            return

        if self.best_value is None:
            self.best_value = current_value
            return

        if self.mode == 'min':
            improved = current_value < self.best_value - self.min_delta
        else:
            improved = current_value > self.best_value + self.min_delta

        if improved:
            self.best_value = current_value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop_training = True
                print(f"Early stopping triggered after {epoch+1} epochs")

    def __call__(self, val_loss: float) -> bool:
        """Compatibility helper for direct loss-based early stopping checks."""
        self.on_epoch_end(0, {self.monitor: val_loss})
        return self.should_stop()

    def should_stop(self) -> bool:
        return self.should_stop_training

    def reset(self):
        self.best_value = None
        self.counter = 0
        self.should_stop_training = False


class ModelCheckpoint(Callback):
    """Save model checkpoints based on monitored metric."""

    def __init__(
        self,
        filepath: str,
        monitor: str = 'val_acc',
        mode: str = 'max',
        save_best_only: bool = True,
        save_frequency: int = 5
    ):
        self.filepath = Path(filepath)
        self.monitor = monitor
        self.mode = mode
        self.save_best_only = save_best_only
        self.save_frequency = save_frequency

        self.best_value = None
        self.filepath.parent.mkdir(parents=True, exist_ok=True)

    def on_epoch_end(self, epoch: int, logs: Dict[str, Any]):
        current_value = logs.get(self.monitor)

        if current_value is None:
            return

        should_save = False

        if self.save_best_only:
            if self.best_value is None:
                should_save = True
                self.best_value = current_value
            elif self.mode == 'max':
                if current_value > self.best_value:
                    should_save = True
                    self.best_value = current_value
            else:
                if current_value < self.best_value:
                    should_save = True
                    self.best_value = current_value
        else:
            should_save = (epoch + 1) % self.save_frequency == 0

        if should_save:
            print(f"Saving checkpoint at epoch {epoch+1}")

    def save_checkpoint(self, model: nn.Module, optimizer, epoch: int, filepath: str):
        checkpoint = {
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict() if optimizer else None,
            'epoch': epoch,
            'best_value': self.best_value
        }
        torch.save(checkpoint, filepath)


class LRSchedulerCallback(Callback):
    """Callback to step learning rate scheduler."""

    def __init__(self, scheduler, monitor: str = 'val_loss'):
        self.scheduler = scheduler
        self.monitor = monitor

    def on_epoch_end(self, epoch: int, logs: Dict[str, Any]):
        if self.scheduler is None:
            return

        metric = logs.get(self.monitor)
        if metric is not None:
            if hasattr(self.scheduler, 'step'):
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(metric)
                else:
                    self.scheduler.step()


class TensorBoardCallback(Callback):
    """Callback for TensorBoard logging."""

    def __init__(self, log_dir: str):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        try:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(self.log_dir)
        except ImportError:
            self.writer = None
            print("TensorBoard not available. Install tensorboard to use this callback.")

    def on_epoch_end(self, epoch: int, logs: Dict[str, Any]):
        if self.writer is None:
            return

        for key, value in logs.items():
            if isinstance(value, (int, float)):
                self.writer.add_scalar(key, value, epoch)

    def on_train_end(self):
        if self.writer:
            self.writer.close()


class CSVLogger(Callback):
    """Callback to log metrics to CSV file."""

    def __init__(self, filepath: str, append: bool = False):
        self.filepath = Path(filepath)
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        self.append = append

        if append and self.filepath.exists():
            with open(self.filepath, 'r') as f:
                self.keys = f.readline().strip().split(',')
        else:
            self.keys = None

        self.writer = None
        self.file = None

    def on_train_start(self):
        if self.append and self.filepath.exists():
            self.file = open(self.filepath, 'a', newline='')
            self.writer = csv.writer(self.file)
        else:
            self.file = open(self.filepath, 'w', newline='')
            self.writer = csv.writer(self.file)

    def on_epoch_end(self, epoch: int, logs: Dict[str, Any]):
        if self.keys is None:
            self.keys = list(logs.keys())
            if self.file is None or self.writer is None:
                self.file = open(self.filepath, 'w', newline='')
                self.writer = csv.writer(self.file)
            self.writer.writerow(['epoch'] + self.keys)

        row = [epoch] + [logs.get(k, '') for k in self.keys]
        self.writer.writerow(row)
        self.file.flush()

    def on_train_end(self):
        if hasattr(self, 'file') and self.file:
            self.file.close()


class ProgressCallback(Callback):
    """Callback to print training progress."""

    def __init__(self, print_frequency: int = 10):
        self.print_frequency = print_frequency

    def on_epoch_end(self, epoch: int, logs: Dict[str, Any]):
        train_loss = logs.get('train_loss', 0)
        train_acc = logs.get('train_acc', 0)
        val_loss = logs.get('val_loss', 0)
        val_acc = logs.get('val_acc', 0)

        print(f"Epoch {epoch+1} - "
              f"train_loss: {train_loss:.4f}, train_acc: {train_acc:.2f}%, "
              f"val_loss: {val_loss:.4f}, val_acc: {val_acc:.2f}%")


class GradientClippingCallback(Callback):
    """Callback to clip gradients during training."""

    def __init__(self, max_norm: float = 1.0):
        self.max_norm = max_norm

    def on_batch_end(self, batch: int, logs: Dict[str, Any]):
        model = logs.get('model')
        if model is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), self.max_norm)


def get_callbacks(
    config: Dict[str, Any],
    log_dir: str = 'logs',
    checkpoint_dir: str = 'checkpoints'
) -> List[Callback]:
    """Create list of callbacks from config.

    Args:
        config: Configuration dictionary
        log_dir: Directory for logs
        checkpoint_dir: Directory for checkpoints

    Returns:
        List of callback instances
    """
    callbacks = []

    early_stopping_config = config.get('early_stopping', False)
    if early_stopping_config:
        if isinstance(early_stopping_config, dict):
            patience = early_stopping_config.get('patience', 10)
            min_delta = early_stopping_config.get('min_delta', 0.001)
            monitor = early_stopping_config.get('monitor', 'val_loss')
            mode = early_stopping_config.get('mode', 'min')
        else:
            patience = config.get('early_stopping_patience', 10)
            min_delta = config.get('early_stopping_min_delta', 0.001)
            monitor = 'val_loss'
            mode = 'min'

        callbacks.append(EarlyStopping(
            patience=patience,
            min_delta=min_delta,
            monitor=monitor,
            mode=mode,
        ))

    if config.get('use_tensorboard', True):
        callbacks.append(TensorBoardCallback(log_dir))

    callbacks.append(CSVLogger(os.path.join(log_dir, 'metrics.csv')))

    callbacks.append(ProgressCallback())

    return callbacks
