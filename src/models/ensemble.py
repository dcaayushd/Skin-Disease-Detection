"""Ensemble Model for Improved Predictions"""

from typing import List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseModel


class EnsembleModel(BaseModel):
    """Ensemble of multiple models with voting/averaging."""

    def __init__(
        self,
        models: List[nn.Module],
        strategy: str = 'weighted',
        weights: Optional[List[float]] = None
    ):
        """Initialize ensemble.

        Args:
            models: List of trained models
            strategy: 'voting', 'averaging', 'weighted', or 'mean_logits'
            weights: Weights for weighted averaging (optional)
        """
        super().__init__(num_classes=7, dropout=0.0)

        self.models = nn.ModuleList(models)
        self.strategy = strategy
        self.num_models = len(models)

        if weights is None:
            self.weights = [1.0 / self.num_models] * self.num_models
        else:
            total = sum(weights)
            self.weights = [w / total for w in weights]

        self._num_classes = None
        for model in models:
            if hasattr(model, 'num_classes'):
                self._num_classes = model.num_classes
                break

    @property
    def num_classes(self) -> int:
        if self._num_classes is not None:
            return self._num_classes
        return 7

    @num_classes.setter
    def num_classes(self, value: int):
        self._num_classes = value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through ensemble."""
        if self.strategy == "mean_logits":
            # Fit a single temperature to this combined score. Preserve gradients
            # for maps of the actual ensemble decision.
            return self._average([member(x) for member in self.models])
        outputs = []

        for model in self.models:
            with torch.no_grad():
                output = model(x) / getattr(model, 'temperature', 1.0)
                outputs.append(output)

        if self.strategy == 'voting':
            return self._voting(outputs)
        elif self.strategy == 'weighted':
            return self._weighted_average(outputs)
        else:
            return self._average(outputs)

    def _average(self, outputs: List[torch.Tensor]) -> torch.Tensor:
        """Simple averaging of outputs."""
        stacked = torch.stack(outputs, dim=0)
        return torch.mean(stacked, dim=0)

    def _weighted_average(self, outputs: List[torch.Tensor]) -> torch.Tensor:
        """Weighted averaging of outputs."""
        weighted_outputs = []
        for output, weight in zip(outputs, self.weights):
            weighted_outputs.append(output * weight)

        stacked = torch.stack(weighted_outputs, dim=0)
        return torch.sum(stacked, dim=0)

    def _voting(self, outputs: List[torch.Tensor]) -> torch.Tensor:
        """Majority voting on predictions."""
        predictions = []
        for output in outputs:
            pred = torch.argmax(output, dim=1)
            predictions.append(pred)

        predictions = torch.stack(predictions, dim=0)

        result = torch.zeros(
            outputs[0].shape[0],
            outputs[0].shape[1],
            device=outputs[0].device
        )

        for i in range(outputs[0].shape[0]):
            votes = predictions[:, i]
            unique, counts = torch.unique(votes, return_counts=True)
            winner = unique[torch.argmax(counts)]

            probs = F.softmax(outputs[0][i], dim=0)
            result[i] = probs * 0

            result[i, winner] = 1.0

        return result

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Get probability predictions from ensemble."""
        if self.strategy == "mean_logits":
            from .views import view_logits

            self.eval()
            with torch.inference_mode():
                logits = view_logits(self, x).mean(0)
                return F.softmax(logits / getattr(self, "temperature", 1.0), dim=1)
        outputs = []
        for model in self.models:
            model.eval()
            with torch.no_grad():
                output = model(x) / getattr(model, 'temperature', 1.0)
                probs = F.softmax(output, dim=1)
                outputs.append(probs)

        if self.strategy == 'weighted':
            return self._weighted_average(outputs)
        else:
            return self._average(outputs)

    def get_model_predictions(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Get predictions from each individual model."""
        predictions = []
        for model in self.models:
            model.eval()
            with torch.no_grad():
                output = model(x)
                predictions.append(output)
        return predictions


class MetaLearnerEnsemble(nn.Module):
    """Ensemble with a meta-learner for combining predictions."""

    def __init__(
        self,
        models: List[nn.Module],
        num_classes: int,
        meta_hidden_dim: int = 128
    ):
        super().__init__()

        self.models = nn.ModuleList(models)
        self.num_classes = num_classes
        self.num_models = len(models)

        self.meta_learner = nn.Sequential(
            nn.Linear(self.num_models * num_classes, meta_hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(meta_hidden_dim, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = []

        for model in self.models:
            with torch.no_grad():
                output = model(x)
                features.append(output)

        combined = torch.cat(features, dim=1)
        return self.meta_learner(combined)


class StackingEnsemble(nn.Module):
    """Stacking ensemble with meta-features."""

    def __init__(
        self,
        base_models: List[nn.Module],
        num_classes: int,
        use_proba: bool = True
    ):
        super().__init__()

        self.base_models = nn.ModuleList(base_models)
        self.num_classes = num_classes
        self.use_proba = use_proba

        feature_dim = len(base_models) * num_classes

        self.meta_classifier = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_outputs = []

        for model in self.base_models:
            output = model(x)
            if self.use_proba:
                output = F.softmax(output, dim=1)
            base_outputs.append(output)

        meta_features = torch.cat(base_outputs, dim=1)
        return self.meta_classifier(meta_features)


def create_ensemble(
    model_paths: List[str],
    model_type: str = 'resnet50',
    num_classes: int = 7,
    strategy: str = 'weighted',
    device: str = 'cuda'
) -> EnsembleModel:
    """Create ensemble from saved model checkpoints.

    Args:
        model_paths: List of paths to saved models
        model_type: Type of model architecture
        num_classes: Number of classes
        strategy: Ensemble strategy
        device: Device to load models on

    Returns:
        EnsembleModel instance
    """
    from .runtime import load_checkpoint

    if not model_paths:
        raise ValueError("At least one checkpoint is required.")
    config = {'model': {'architecture': model_type}, 'data': {'num_classes': num_classes}}
    models = [load_checkpoint(path, device, config) for path in model_paths]
    for model in models[1:]:
        for key in ('class_names', 'image_size', 'mean', 'std'):
            if list(getattr(model, key)) != list(getattr(models[0], key)):
                raise ValueError(f"Inconsistent {key} in ensemble checkpoints.")
    return EnsembleModel(models, strategy=strategy).eval()


def add_model_to_ensemble(
    ensemble: EnsembleModel,
    model: nn.Module,
    weight: float = 1.0
) -> EnsembleModel:
    """Add a model to an existing ensemble.

    Args:
        ensemble: Existing ensemble
        model: Model to add
        weight: Weight for the new model

    Returns:
        Updated ensemble
    """
    new_models = list(ensemble.models) + [model]
    new_weights = ensemble.weights + [weight]

    return EnsembleModel(
        models=new_models,
        strategy=ensemble.strategy,
        weights=new_weights
    )
