"""Main Trainer Class for Skin Disease Detection"""

import math
from pathlib import Path
from typing import Optional, Dict, Any, List
import json

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..models.base import ModelCheckpoint
from .callbacks import CSVLogger, EarlyStopping

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None


class Trainer:
    """Main trainer class for model training and validation."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: Optional[nn.Module] = None,
        optimizer: Optional[optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        device: str = 'cuda',
        callbacks: Optional[List] = None,
        log_dir: str = 'logs',
        checkpoint_dir: str = 'checkpoints',
        use_tensorboard: bool = True,
    ):
        """Initialize trainer.

        Args:
            model: Model to train
            train_loader: Training data loader
            val_loader: Validation data loader
            criterion: Loss function
            optimizer: Optimizer
            scheduler: Learning rate scheduler
            device: Device to use
            callbacks: List of callback objects
            log_dir: Directory for logs
            checkpoint_dir: Directory for checkpoints
            use_tensorboard: Use tensorboard logging
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device

        if len(train_loader) == 0:
            raise ValueError(
                "Training loader is empty. Check dataset size, splits, and batch size."
            )
        if len(val_loader) == 0:
            raise ValueError(
                "Validation loader is empty. Check dataset size, splits, and batch size."
            )

        self.criterion = criterion or nn.CrossEntropyLoss()
        self.optimizer = optimizer or optim.Adam(model.parameters(), lr=0.001)
        self.scheduler = scheduler

        self.callbacks = callbacks or []
        self.use_tensorboard = use_tensorboard

        self.log_dir = Path(log_dir)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        if use_tensorboard and SummaryWriter is not None:
            self.writer = SummaryWriter(self.log_dir)
        else:
            self.writer = None
            if use_tensorboard:
                print("TensorBoard is not installed; continuing without TensorBoard logging.")

        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'learning_rate': [],
            'val_f1_macro': [],
        }

        self.best_f1 = -1.0
        self.best_val_acc = 0.0
        self.best_val_loss = float('inf')
        self.current_epoch = 0
        self.global_step = 0
        self.total_epochs = 0
        self.run_settings = None

    def train(
        self, epochs: int, start_epoch: int = 0, gradient_clip: Optional[float] = None
    ) -> Dict[str, List]:
        """Run full training loop.

        Args:
            epochs: Number of epochs to train
            start_epoch: Starting epoch number
            gradient_clip: Gradient clipping value

        Returns:
            Training history dictionary
        """
        self.model.train()
        self.total_epochs = epochs
        for callback in self.callbacks:
            if isinstance(callback, EarlyStopping):
                callback.reset()
            callback.on_train_start()
            # Rebuild the log and patience counter from completed epochs only.
            # A process may have exited between saving last.pth and writing CSV.
            replay = isinstance(callback, EarlyStopping) or (
                isinstance(callback, CSVLogger) and not callback.append
            )
            if start_epoch and replay:
                for previous in range(start_epoch):
                    callback.on_epoch_end(previous, self._epoch_logs(previous))

        for epoch in range(start_epoch, epochs):
            if self._check_early_stop():
                break
            self.current_epoch = epoch
            sampler = getattr(self.train_loader, "sampler", None)
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)

            train_loss, train_acc = self.train_epoch(gradient_clip)
            val_loss, val_acc = self.validate()

            if not math.isfinite(val_loss):
                raise FloatingPointError("Non-finite validation loss")
            self.history['val_f1_macro'].append(self.val_f1_macro)
            lr = self.optimizer.param_groups[0]['lr']
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['learning_rate'].append(lr)

            if isinstance(self.scheduler, ReduceLROnPlateau):
                self.scheduler.step(val_loss)
            elif self.scheduler is not None and not self._step_per_batch:
                self.scheduler.step()

            self._log_epoch(epoch, train_loss, train_acc, val_loss, val_acc, lr)
            self._save_checkpoint(epoch, val_loss, val_acc)

            for callback in self.callbacks:
                callback.on_epoch_end(epoch, self._epoch_logs(-1))

            if self._check_early_stop():
                print(f"Early stopping at epoch {epoch}")
                break

        if self.writer:
            self.writer.close()
        for callback in self.callbacks:
            callback.on_train_end()

        return self.history

    def _epoch_logs(self, index):
        """Use the same CSV column order for fresh epochs and restored history."""
        logs = {}
        for key in (
            "train_loss",
            "train_acc",
            "val_loss",
            "val_acc",
            "val_f1_macro",
            "learning_rate",
        ):
            values = self.history.get(key, [])
            logs["lr" if key == "learning_rate" else key] = (
                values[index] if values and index < len(values) else None
            )
        return logs

    @property
    def _step_per_batch(self):
        return isinstance(
            self.scheduler, (optim.lr_scheduler.CyclicLR, optim.lr_scheduler.OneCycleLR)
        )

    def train_epoch(self, gradient_clip: Optional[float] = None) -> tuple:
        """Train for one epoch."""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        mass = 0.0
        pbar = tqdm(self.train_loader, mininterval=2, desc=f'Epoch {self.current_epoch + 1}')
        for batch_idx, (inputs, targets) in enumerate(pbar):
            inputs, targets = inputs.to(self.device), targets.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, targets)

            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()

            if gradient_clip:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), gradient_clip)

            self.optimizer.step()

            if self._step_per_batch:
                self.scheduler.step()
            # Weighted CE divides by the sum of target weights in this batch.
            weights = getattr(self.criterion, 'weight', None)
            size = weights[targets].sum().item() if weights is not None else targets.size(0)
            running_loss += loss.item() * size
            mass += size
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

            self.global_step += 1

            pbar.set_postfix(
                {'loss': running_loss / mass, 'acc': 100.0 * correct / total}, refresh=False
            )

            if self.writer and batch_idx % 10 == 0:
                self.writer.add_scalar('Train/StepLoss', loss.item(), self.global_step)

        epoch_loss = running_loss / mass
        epoch_acc = 100.0 * correct / total

        return epoch_loss, epoch_acc

    @torch.inference_mode()
    def validate(self) -> tuple:
        """Report unweighted validation NLL and macro F1 over the whole fold."""
        self.model.eval()
        nll = 0.0
        counts = None
        for images, targets in self.val_loader:
            outputs = self.model(images.to(self.device))
            targets = targets.to(self.device)
            nll += nn.functional.cross_entropy(outputs, targets, reduction='sum').item()
            n = outputs.size(1)
            indices = (targets * n + outputs.argmax(1)).cpu()
            batch = torch.bincount(indices, minlength=n * n).reshape(n, n)
            counts = batch if counts is None else counts + batch
        support = counts.sum(0) + counts.sum(1)
        self.val_f1_macro = (2 * counts.diag() / support.clamp_min(1)).mean().item()
        total = counts.sum().item()
        return nll / total, 100.0 * counts.diag().sum().item() / total

    def predict(self, data_loader: DataLoader) -> Dict[str, Any]:
        """Make predictions on a data loader."""
        self.model.eval()
        all_preds = []
        all_probs = []
        all_labels = []

        with torch.no_grad():
            for inputs, labels in data_loader:
                inputs = inputs.to(self.device)
                outputs = self.model(inputs)
                probs = torch.softmax(outputs, dim=1)
                _, preds = outputs.max(1)

                all_preds.extend(preds.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
                all_labels.extend(labels.numpy())

        return {'predictions': all_preds, 'probabilities': all_probs, 'labels': all_labels}

    def _log_epoch(
        self,
        epoch: int,
        train_loss: float,
        train_acc: float,
        val_loss: float,
        val_acc: float,
        lr: float,
    ):
        """Log epoch results."""
        print(f"\nEpoch {epoch + 1}/{self.total_epochs or epoch + 1}")
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
        print(f"Validation macro F1: {self.val_f1_macro:.4f}")
        print(f"Learning Rate: {lr:.6f}")
        print("-" * 50)

        if self.writer:
            self.writer.add_scalar('Loss/Train', train_loss, epoch)
            self.writer.add_scalar('Loss/Val', val_loss, epoch)
            self.writer.add_scalar('Accuracy/Train', train_acc, epoch)
            self.writer.add_scalar('Accuracy/Val', val_acc, epoch)
            self.writer.add_scalar('F1/ValMacro', self.val_f1_macro, epoch)
            self.writer.add_scalar('Learning_Rate', lr, epoch)

    def _save_checkpoint(self, epoch: int, val_loss: float, val_acc: float):
        """Save model checkpoint."""
        is_best = self.val_f1_macro > self.best_f1
        if is_best:
            self.best_f1 = self.val_f1_macro
            self.best_val_acc, self.best_val_loss = val_acc, val_loss

        metadata = {
            key: getattr(self.model, key, None)
            for key in (
                'architecture',
                'num_classes',
                'class_names',
                'image_size',
                'mean',
                'std',
                'seed',
                'split_signature',
                'initial_epoch',
            )
        }
        device = torch.device(self.device)
        accelerator_state = None
        if device.type == "cuda":
            accelerator_state = torch.cuda.get_rng_state(device)
        elif device.type == "mps" and hasattr(torch.mps, "get_rng_state"):
            accelerator_state = torch.mps.get_rng_state()
        for filename in ['best_model.pth', 'last.pth'] if is_best else ['last.pth']:
            ModelCheckpoint.save(
                self.model,
                self.optimizer,
                epoch,
                val_loss,
                val_acc,
                str(self.checkpoint_dir / filename),
                history=self.history,
                global_step=self.global_step,
                run_settings=self.run_settings,
                rng_state=torch.get_rng_state(),
                accelerator=device.type,
                accelerator_state=accelerator_state,
                loader_state=self.train_loader.generator.get_state()
                if getattr(self.train_loader, "generator", None) is not None
                else None,
                val_f1_macro=self.val_f1_macro,
                best_f1=self.best_f1,
                best_val_acc=self.best_val_acc,
                best_val_loss=self.best_val_loss,
                scheduler_state_dict=self.scheduler.state_dict() if self.scheduler else None,
                **metadata,
            )
        self._save_history()

    def _save_history(self):
        """Save training history to JSON."""
        history_path = self.log_dir / 'history.json'
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)

    def _check_early_stop(self) -> bool:
        """Check if any callback triggers early stopping."""
        for callback in self.callbacks:
            if hasattr(callback, 'should_stop') and callback.should_stop():
                return True
        return False

    def load_checkpoint(self, checkpoint_path: str, load_optimizer: bool = True):
        """Load model from checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if load_optimizer and not checkpoint.get("optimizer_state_dict"):
            raise ValueError("Resume requires a training checkpoint with optimizer state.")
        signature = checkpoint.get("split_signature")
        if signature and signature != getattr(self.model, "split_signature", None):
            raise ValueError("Cannot resume with changed training or validation assignments.")
        for field in ("architecture", "class_names", "image_size", "mean", "std", "seed"):
            if field in checkpoint and checkpoint[field] != getattr(self.model, field, None):
                raise ValueError(f"Cannot resume with a different {field}.")
        previous = checkpoint.get("run_settings")
        if previous:
            previous.setdefault("freeze_blocks", 0)
        if previous and self.run_settings != previous:
            raise ValueError("Resume settings differ from the saved training run.")
        if isinstance(self.scheduler, optim.lr_scheduler.OneCycleLR):
            steps = (checkpoint.get("scheduler_state_dict") or {}).get("total_steps")
            if self.scheduler.total_steps != steps:
                raise ValueError("OneCycleLR requires the original number of training steps.")
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.initial_epoch = checkpoint.get("initial_epoch") or 0
        if load_optimizer:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if checkpoint.get("rng_state") is not None:
            torch.set_rng_state(checkpoint["rng_state"])
        device = torch.device(self.device)
        state = checkpoint.get("accelerator_state")
        if state is not None and checkpoint.get("accelerator") == device.type:
            if device.type == "cuda":
                torch.cuda.set_rng_state(state, device)
            elif device.type == "mps" and hasattr(torch.mps, "set_rng_state"):
                torch.mps.set_rng_state(state)
        if checkpoint.get("loader_state") is not None and self.train_loader.generator is not None:
            self.train_loader.generator.set_state(checkpoint["loader_state"])

        self.current_epoch = checkpoint.get('epoch', 0) + 1
        self.global_step = checkpoint.get(
            "global_step", self.current_epoch * len(self.train_loader)
        )
        self.best_val_acc = checkpoint.get('best_val_acc', checkpoint.get('accuracy', 0.0))
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        self.best_f1 = checkpoint.get('best_f1', -1.0)
        if self.scheduler and checkpoint.get('scheduler_state_dict'):
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.history = checkpoint.get('history', self.history)

        self.history.setdefault("val_f1_macro", [])
        print(f"Loaded checkpoint from epoch {self.current_epoch - 1}")

    def get_learning_rate(self) -> float:
        """Get current learning rate."""
        return self.optimizer.param_groups[0]['lr']
