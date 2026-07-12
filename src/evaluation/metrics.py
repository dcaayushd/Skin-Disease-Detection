"""Classification Metrics for Skin Disease Detection"""

from typing import Dict, List, Optional, Tuple
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    cohen_kappa_score,
    classification_report
)


class MetricsCalculator:
    """Calculate comprehensive classification metrics."""

    CLASS_NAMES = [
        'melanoma',
        'melanocytic_nevus',
        'basal_cell_carcinoma',
        'actinic_keratosis',
        'benign_keratosis',
        'dermatofibroma',
        'vascular_lesion'
    ]

    def __init__(self, class_names: Optional[List[str]] = None):
        self.class_names = class_names or self.CLASS_NAMES
        self.num_classes = len(self.class_names)

    def calculate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """Calculate all metrics.

        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Predicted probabilities (optional)

        Returns:
            Dictionary of metrics
        """
        metrics = {}

        metrics['accuracy'] = accuracy_score(y_true, y_pred)

        metrics['precision_macro'] = precision_score(
            y_true, y_pred, average='macro', zero_division=0
        )
        metrics['precision_weighted'] = precision_score(
            y_true, y_pred, average='weighted', zero_division=0
        )

        metrics['recall_macro'] = recall_score(
            y_true, y_pred, average='macro', zero_division=0
        )
        metrics['recall_weighted'] = recall_score(
            y_true, y_pred, average='weighted', zero_division=0
        )

        metrics['f1_macro'] = f1_score(
            y_true, y_pred, average='macro', zero_division=0
        )
        metrics['f1_weighted'] = f1_score(
            y_true, y_pred, average='weighted', zero_division=0
        )

        metrics['cohen_kappa'] = cohen_kappa_score(y_true, y_pred)

        if y_proba is not None:
            try:
                metrics['auc_macro'] = roc_auc_score(
                    y_true, y_proba, average='macro', multi_class='ovr'
                )
                metrics['auc_weighted'] = roc_auc_score(
                    y_true, y_proba, average='weighted', multi_class='ovr'
                )
            except ValueError:
                metrics['auc_macro'] = 0.0
                metrics['auc_weighted'] = 0.0

        return metrics

    def calculate_per_class(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None
    ) -> Dict[str, Dict[str, float]]:
        """Calculate per-class metrics.

        Returns:
            Dictionary with per-class precision, recall, f1
        """
        per_class = {}

        for i, class_name in enumerate(self.class_names):
            y_true_binary = (y_true == i).astype(int)
            y_pred_binary = (y_pred == i).astype(int)

            per_class[class_name] = {
                'precision': precision_score(
                    y_true_binary, y_pred_binary, zero_division=0
                ),
                'recall': recall_score(
                    y_true_binary, y_pred_binary, zero_division=0
                ),
                'f1': f1_score(
                    y_true_binary, y_pred_binary, zero_division=0
                )
            }

            if y_proba is not None:
                try:
                    per_class[class_name]['auc'] = roc_auc_score(
                        y_true_binary, y_proba[:, i]
                    )
                except ValueError:
                    per_class[class_name]['auc'] = 0.0

        return per_class

    def calculate_healthcare_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        positive_class: int = 0
    ) -> Dict[str, float]:
        """Calculate healthcare-specific metrics (sensitivity, specificity).

        Args:
            y_true: True labels
            y_pred: Predicted labels
            positive_class: Index of positive class (e.g., melanoma)

        Returns:
            Dictionary with healthcare metrics
        """
        y_true_binary = (y_true == positive_class).astype(int)
        y_pred_binary = (y_pred == positive_class).astype(int)

        tn = np.sum((y_true_binary == 0) & (y_pred_binary == 0))
        fp = np.sum((y_true_binary == 0) & (y_pred_binary == 1))
        fn = np.sum((y_true_binary == 1) & (y_pred_binary == 0))
        tp = np.sum((y_true_binary == 1) & (y_pred_binary == 1))

        metrics = {}

        metrics['sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        metrics['ppv'] = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        metrics['npv'] = tn / (tn + fn) if (tn + fn) > 0 else 0.0

        metrics['true_positives'] = int(tp)
        metrics['true_negatives'] = int(tn)
        metrics['false_positives'] = int(fp)
        metrics['false_negatives'] = int(fn)

        return metrics

    def get_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> np.ndarray:
        """Get confusion matrix."""
        return confusion_matrix(y_true, y_pred)

    def get_classification_report(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> str:
        """Get sklearn classification report."""
        return classification_report(
            y_true,
            y_pred,
            target_names=self.class_names,
            digits=4
        )

    def format_metrics(self, metrics: Dict[str, float]) -> str:
        """Format metrics as a readable string."""
        lines = [
            "=" * 50,
            "EVALUATION METRICS",
            "=" * 50,
            f"Accuracy:          {metrics['accuracy']:.4f}",
            f"Precision (macro): {metrics['precision_macro']:.4f}",
            f"Recall (macro):    {metrics['recall_macro']:.4f}",
            f"F1 (macro):       {metrics['f1_macro']:.4f}",
            f"Cohen's Kappa:    {metrics['cohen_kappa']:.4f}",
        ]

        if 'auc_macro' in metrics:
            lines.append(f"AUC-ROC (macro):  {metrics['auc_macro']:.4f}")

        lines.append("=" * 50)

        return "\n".join(lines)


def calculate_sensitivity_specificity(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_index: int
) -> Tuple[float, float]:
    """Calculate sensitivity and specificity for a specific class.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_index: Index of class to calculate metrics for

    Returns:
        Tuple of (sensitivity, specificity)
    """
    y_true_binary = (y_true == class_index).astype(int)
    y_pred_binary = (y_pred == class_index).astype(int)

    tp = np.sum((y_true_binary == 1) & (y_pred_binary == 1))
    tn = np.sum((y_true_binary == 0) & (y_pred_binary == 0))
    fp = np.sum((y_true_binary == 0) & (y_pred_binary == 1))
    fn = np.sum((y_true_binary == 1) & (y_pred_binary == 0))

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return sensitivity, specificity


def calculate_bootstrap_confidence_interval(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_func,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95
) -> Tuple[float, float, float]:
    """Calculate bootstrap confidence interval for a metric.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        metric_func: Function to calculate metric
        n_bootstrap: Number of bootstrap samples
        confidence_level: Confidence level

    Returns:
        Tuple of (metric, lower_bound, upper_bound)
    """
    n_samples = len(y_true)
    bootstrap_scores = []

    for _ in range(n_bootstrap):
        indices = np.random.choice(n_samples, n_samples, replace=True)
        score = metric_func(y_true[indices], y_pred[indices])
        bootstrap_scores.append(score)

    bootstrap_scores = np.array(bootstrap_scores)
    metric_value = metric_func(y_true, y_pred)

    alpha = 1 - confidence_level
    lower = np.percentile(bootstrap_scores, alpha / 2 * 100)
    upper = np.percentile(bootstrap_scores, (1 - alpha / 2) * 100)

    return metric_value, lower, upper