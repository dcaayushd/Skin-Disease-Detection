"""Unit tests for Training module"""

import os
import sys
import unittest
import tempfile
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.training.optimizer import get_optimizer, LossWeights
from src.training.scheduler import get_scheduler, CosineAnnealingWarmRestarts
from src.training.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    TensorBoardCallback,
    CSVLogger,
    get_callbacks
)


class TestOptimizer(unittest.TestCase):
    """Test optimizer functions."""

    def setUp(self):
        self.model = nn.Linear(10, 5)

    def test_get_adam(self):
        """Test Adam optimizer."""
        opt = get_optimizer(self.model, 'adam', learning_rate=0.001)
        self.assertIsInstance(opt, torch.optim.Adam)

    def test_get_adamw(self):
        """Test AdamW optimizer."""
        opt = get_optimizer(self.model, 'adamw', learning_rate=0.001)
        self.assertIsInstance(opt, torch.optim.AdamW)

    def test_get_sgd(self):
        """Test SGD optimizer."""
        opt = get_optimizer(self.model, 'sgd', learning_rate=0.01, momentum=0.9)
        self.assertIsInstance(opt, torch.optim.SGD)

    def test_get_rmsprop(self):
        """Test RMSprop optimizer."""
        opt = get_optimizer(self.model, 'rmsprop', learning_rate=0.001)
        self.assertIsInstance(opt, torch.optim.RMSprop)

    def test_invalid_optimizer(self):
        """Test invalid optimizer raises error."""
        with self.assertRaises(ValueError):
            get_optimizer(self.model, 'invalid_optimizer')

    def test_loss_weights(self):
        """Test LossWeights class."""
        counts = [100, 200, 150, 80, 90, 70, 60]
        weights = LossWeights(counts)

        result = weights.get_weights()
        self.assertEqual(len(result), 7)
        self.assertTrue(torch.all(result > 0))


class TestScheduler(unittest.TestCase):
    """Test learning rate schedulers."""

    def setUp(self):
        self.model = nn.Linear(10, 5)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)

    def test_reduce_on_plateau(self):
        """Test ReduceLROnPlateau scheduler."""
        scheduler = get_scheduler(self.optimizer, 'reduce_on_plateau', patience=5)
        self.assertIsInstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau)

    def test_step_lr(self):
        """Test StepLR scheduler."""
        scheduler = get_scheduler(self.optimizer, 'step', step_size=10, gamma=0.1)
        self.assertIsInstance(scheduler, torch.optim.lr_scheduler.StepLR)

    def test_multistep_lr(self):
        """Test MultiStepLR scheduler."""
        scheduler = get_scheduler(
            self.optimizer, 'multistep',
            milestones=[30, 60], gamma=0.1
        )
        self.assertIsInstance(scheduler, torch.optim.lr_scheduler.MultiStepLR)

    def test_cosine_annealing(self):
        """Test CosineAnnealingLR scheduler."""
        scheduler = get_scheduler(self.optimizer, 'cosine', T_max=50)
        self.assertIsInstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingLR)

    def test_exponential_lr(self):
        """Test ExponentialLR scheduler."""
        scheduler = get_scheduler(self.optimizer, 'exponential', gamma=0.95)
        self.assertIsInstance(scheduler, torch.optim.lr_scheduler.ExponentialLR)

    def test_cyclic_lr(self):
        """Test CyclicLR scheduler."""
        scheduler = get_scheduler(
            self.optimizer, 'cyclic',
            base_lr=1e-5, max_lr=1e-3
        )
        self.assertIsInstance(scheduler, torch.optim.lr_scheduler.CyclicLR)

    def test_no_scheduler(self):
        """Test None scheduler."""
        scheduler = get_scheduler(self.optimizer, 'none')
        self.assertIsNone(scheduler)

    def test_invalid_scheduler(self):
        """Test invalid scheduler raises error."""
        with self.assertRaises(ValueError):
            get_scheduler(self.optimizer, 'invalid_scheduler')


class TestCallbacks(unittest.TestCase):
    """Test callback classes."""

    def test_early_stopping(self):
        """Test EarlyStopping callback."""
        callback = EarlyStopping(patience=5, min_delta=0.01)

        self.assertFalse(callback.should_stop())
        callback(0.5)
        self.assertFalse(callback.should_stop())

        for _ in range(5):
            callback(0.6)

        self.assertTrue(callback.should_stop())

    def test_early_stopping_reset(self):
        """Test EarlyStopping reset."""
        callback = EarlyStopping(patience=3)
        callback(0.5)
        for _ in range(3):
            callback(0.6)

        self.assertTrue(callback.should_stop())

        callback.reset()
        self.assertFalse(callback.should_stop())

    def test_csv_logger(self):
        """Test CSVLogger callback."""
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.csv') as f:
            temp_path = f.name

        try:
            logger = CSVLogger(temp_path, append=False)
            logger.on_train_start()

            logs = {'loss': 0.5, 'accuracy': 80.0}
            logger.on_epoch_end(0, logs)

            logger.on_train_end()

            with open(temp_path, 'r') as f:
                content = f.read()
                self.assertIn('epoch', content)
                self.assertIn('loss', content)
        finally:
            Path(temp_path).unlink(missing_ok=True)

    def test_progress_callback(self):
        """Test ProgressCallback."""
        from src.training.callbacks import ProgressCallback

        callback = ProgressCallback()
        logs = {
            'train_loss': 0.5,
            'train_acc': 80.0,
            'val_loss': 0.6,
            'val_acc': 75.0
        }

        callback.on_epoch_end(0, logs)

    def test_get_callbacks(self):
        """Test get_callbacks factory."""
        config = {
            'early_stopping': True,
            'early_stopping_patience': 5,
            'use_tensorboard': False
        }

        callbacks = get_callbacks(config, log_dir='logs', checkpoint_dir='checkpoints')
        self.assertIsInstance(callbacks, list)


class TestTrainingIntegration(unittest.TestCase):
    """Integration tests for training components."""

    def test_optimizer_scheduler_integration(self):
        """Test optimizer and scheduler work together."""
        model = nn.Linear(10, 5)
        optimizer = get_optimizer(model, 'adam', learning_rate=0.001)
        scheduler = get_scheduler(optimizer, 'reduce_on_plateau', patience=5)

        initial_lr = optimizer.param_groups[0]['lr']

        for _ in range(10):
            optimizer.zero_grad()
            inputs = torch.randn(4, 10)
            targets = torch.randn(4, 5)
            loss = nn.MSELoss()(model(inputs), targets)
            loss.backward()
            optimizer.step()
            scheduler.step(0.5)

    def test_callback_chain(self):
        """Test callback chain works correctly."""
        early_stop = EarlyStopping(patience=2)

        logs = {'train_loss': 0.5, 'val_loss': 0.6}
        for i in range(5):
            logs['epoch'] = i
            early_stop.on_epoch_end(i, logs)

        self.assertTrue(early_stop.should_stop())


if __name__ == '__main__':
    unittest.main()
