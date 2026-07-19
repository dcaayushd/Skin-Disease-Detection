"""Model Evaluator Class"""

from pathlib import Path
from typing import Dict, Any, Optional, List
import json

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm

from .metrics import MetricsCalculator, reliability_bins
from ..models.review import candidate_mask
from ..models.views import DEFAULT_THRESHOLD, score_views, view_logits


class ModelEvaluator:
    """Comprehensive model evaluation."""

    def __init__(
        self, model: nn.Module, device: str = 'cuda', class_names: Optional[List[str]] = None
    ):
        """Initialize evaluator.

        Args:
            model: Model to evaluate
            device: Device to use
            class_names: List of class names
        """
        self.model = model.to(device)
        self.device = device
        self.class_names = class_names or MetricsCalculator.CLASS_NAMES
        self.metrics_calc = MetricsCalculator(self.class_names)

    def evaluate(self, data_loader: DataLoader, return_predictions: bool = False) -> Dict[str, Any]:
        """Evaluate model on a data loader.

        Args:
            data_loader: Data loader to evaluate on
            return_predictions: Whether to return predictions

        Returns:
            Dictionary with metrics and optionally predictions
        """
        self.model.eval()

        all_preds = []
        all_labels = []
        all_probs = []
        low_scores, disagreements = [], []

        with torch.no_grad():
            for inputs, labels in tqdm(data_loader, desc='Evaluating'):
                inputs = inputs.to(self.device)

                probs, _, low, disagreement = score_views(
                    view_logits(self.model, inputs), getattr(self.model, "temperature", 1.0)
                )
                preds = probs.argmax(1)
                low_scores.extend(low.tolist())
                disagreements.extend(disagreement.tolist())

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.numpy())
                all_probs.extend(probs.cpu().numpy())

        y_true = np.array(all_labels)
        y_pred = np.array(all_preds)
        y_proba = np.array(all_probs)

        metrics = self.metrics_calc.calculate(y_true, y_pred, y_proba)
        per_class = self.metrics_calc.calculate_per_class(y_true, y_pred, y_proba)
        confusion = self.metrics_calc.get_confusion_matrix(y_true, y_pred)
        flagged = np.logical_or(low_scores, disagreements)
        errors = y_pred != y_true
        groups = getattr(data_loader.dataset, "group_ids", None)
        if not isinstance(data_loader.sampler, torch.utils.data.SequentialSampler) or (
            groups is not None and len(groups) != len(y_true)
        ):
            groups = None
        lesions = (
            self.metrics_calc.pool_lesions(y_true, y_proba, groups) if groups is not None else None
        )
        policy = getattr(self.model, "review_policy", None)
        extra = {}
        if policy:
            candidates = candidate_mask(torch.from_numpy(y_proba), policy).numpy()
            included = candidates[np.arange(len(y_true)), y_true]
            sizes = candidates.sum(axis=1)
            extra = dict(
                multiple_candidates=int((sizes > 1).sum()),
                average_size=float(sizes.mean()),
                label_coverage=float(included.mean()),
                original_flagged=int(flagged.sum()),
                original_flagged_errors=int((flagged & errors).sum()),
            )
            if lesions is not None:
                unique, inverse = np.unique(groups, return_inverse=True)
                all_views = np.ones(len(unique), dtype=bool)
                np.logical_and.at(all_views, inverse, included)
                extra["lesion_coverage"] = float(all_views.mean())
            for index, name in enumerate(self.class_names):
                rows = y_true == index
                per_class[name]["candidate_count"] = int(candidates[:, index].sum())
                per_class[name]["included"] = int(included[rows].sum())
                per_class[name]["original_unflagged_errors"] = int((rows & errors & ~flagged).sum())
            flagged |= sizes > 1
        for index, name in enumerate(self.class_names):
            per_class[name]['unflagged_errors'] = int(((y_true == index) & errors & ~flagged).sum())

        results = {
            "lesions": lesions,
            "reliability": reliability_bins(y_true, y_pred, y_proba),
            'review': {
                **extra,
                'threshold': DEFAULT_THRESHOLD,
                'low_score': sum(low_scores),
                'disagreement': sum(disagreements),
                'flagged': int(flagged.sum()),
                'flagged_errors': int((flagged & errors).sum()),
                'unflagged_errors': int((~flagged & errors).sum()),
            },
            'metrics': metrics,
            'classes': list(self.class_names),
            'temperature': getattr(self.model, 'temperature', 1.0),
            'per_class': per_class,
            'confusion_matrix': confusion.tolist(),
        }

        if return_predictions:
            results['predictions'] = y_pred.tolist()
            results['probabilities'] = y_proba.tolist()
            results['labels'] = y_true.tolist()
            results['flagged'] = flagged.tolist()

        return results

    def evaluate_healthcare(
        self, data_loader: DataLoader, disease_class: str = 'melanoma'
    ) -> Dict[str, Any]:
        """Evaluate with healthcare-specific metrics.

        Args:
            data_loader: Data loader
            disease_class: Class to treat as positive (disease)

        Returns:
            Healthcare metrics
        """
        results = self.evaluate(data_loader, return_predictions=True)

        class_index = self.class_names.index(disease_class)

        y_true = np.array(results['labels'])
        y_pred = np.array(results['predictions'])

        healthcare_metrics = self.metrics_calc.calculate_healthcare_metrics(
            y_true, y_pred, positive_class=class_index
        )

        results['healthcare_metrics'] = healthcare_metrics

        return results

    def cross_validate(
        self, dataset, n_folds: int = 5, batch_size: int = 32, **kwargs
    ) -> Dict[str, Any]:
        """Summarize a fixed model on folds of an independent dataset.

        No training takes place here. For cross-validation of a training
        procedure, train a new model on each group-disjoint training fold.

        Args:
            dataset: Full dataset
            n_folds: Number of folds
            batch_size: Batch size for loaders
            **kwargs: Additional arguments

        Returns:
            Cross-validation results
        """
        from sklearn.model_selection import KFold

        kfold = KFold(n_splits=n_folds, shuffle=True, random_state=42)
        fold_results = []

        indices = list(range(len(dataset)))

        for fold, (train_idx, val_idx) in enumerate(kfold.split(indices)):
            print(f"\nFold {fold + 1}/{n_folds}")

            from torch.utils.data import Subset

            val_subset = Subset(dataset, val_idx)
            val_loader = DataLoader(
                val_subset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=kwargs.get('num_workers', 4),
            )

            fold_result = self.evaluate(val_loader)
            fold_results.append(fold_result)

        cv_metrics = self._aggregate_cv_results(fold_results)

        return {
            'fold_results': fold_results,
            'cv_mean': cv_metrics['mean'],
            'cv_std': cv_metrics['std'],
        }

    def _aggregate_cv_results(self, fold_results: List[Dict]) -> Dict:
        """Aggregate cross-validation results."""
        metrics_names = set.intersection(*(set(fold['metrics']) for fold in fold_results))

        aggregated = {}

        for metric_name in metrics_names:
            values = [fold['metrics'][metric_name] for fold in fold_results]
            if any(value is None for value in values):
                continue
            aggregated[metric_name] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'values': values,
            }

        return {
            'mean': {k: v['mean'] for k, v in aggregated.items()},
            'std': {k: v['std'] for k, v in aggregated.items()},
        }

    def get_top_errors(self, data_loader: DataLoader, n_errors: int = 20) -> List[Dict[str, Any]]:
        """Get samples with highest prediction errors.

        Args:
            data_loader: Data loader
            n_errors: Number of errors to return

        Returns:
            List of error cases with confidence and true labels
        """
        self.model.eval()

        errors = []

        with torch.no_grad():
            for idx, (inputs, labels) in enumerate(data_loader):
                inputs = inputs.to(self.device)

                probs, *_ = score_views(
                    view_logits(self.model, inputs), getattr(self.model, "temperature", 1.0)
                )
                confidences, preds = torch.max(probs, 1)

                for i in range(len(labels)):
                    true_label = labels[i].item()
                    pred_label = preds[i].item()
                    confidence = confidences[i].item()

                    if pred_label != true_label:
                        errors.append(
                            {
                                'index': idx * data_loader.batch_size + i,
                                'true_label': self.class_names[true_label],
                                'predicted_label': self.class_names[pred_label],
                                'confidence': confidence,
                                'probabilities': probs[i].cpu().numpy().tolist(),
                            }
                        )

        errors.sort(key=lambda x: x['confidence'], reverse=True)
        return errors[:n_errors]

    def save_results(self, results: Dict[str, Any], output_path: str):
        """Save evaluation results to JSON."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2, allow_nan=False)

        print(f"Results saved to {output_path}")

    def print_results(self, results: Dict[str, Any]):
        """Print evaluation results."""
        metrics = results['metrics']

        print("\n" + "=" * 60)
        print("MODEL EVALUATION RESULTS")
        print("=" * 60)

        print("\nOverall Metrics:")
        print(f"  Accuracy:         {metrics['accuracy']:.4f}")
        print(f"  Precision (macro): {metrics['precision_macro']:.4f}")
        print(f"  Recall (macro):    {metrics['recall_macro']:.4f}")
        print(f"  F1 Score (macro):  {metrics['f1_macro']:.4f}")
        if metrics['cohen_kappa'] is not None:
            print(f"  Cohen's Kappa:    {metrics['cohen_kappa']:.4f}")
        print(f"  ECE (15 bins):    {metrics['ece']:.4f}")

        if 'auc_macro' in metrics:
            print(f"  AUC-ROC (macro):  {metrics['auc_macro']:.4f}")

        print("\nPer-Class Metrics:")
        print("-" * 60)
        print(f"{'Class':<25} {'Precision':>10} {'Recall':>10} {'F1':>10}")
        print("-" * 60)

        for class_name, class_metrics in results['per_class'].items():
            print(
                f"{class_name:<25} {class_metrics['precision']:>10.4f} "
                f"{class_metrics['recall']:>10.4f} {class_metrics['f1']:>10.4f}"
            )

        print("=" * 60)
        if 'labels' in results and 'predictions' in results:
            print("\nClassification Report:")
            print(
                self.metrics_calc.get_classification_report(
                    np.array(results.get('labels', [])), np.array(results.get('predictions', []))
                )
            )
