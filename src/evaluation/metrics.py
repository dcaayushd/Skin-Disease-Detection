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
    classification_report,
)


from .. import labels


class MetricsCalculator:
    """Calculate comprehensive classification metrics."""

    CLASS_NAMES = labels.CLASS_NAMES

    def __init__(self, class_names: Optional[List[str]] = None):
        self.class_names = class_names or self.CLASS_NAMES
        self.num_classes = len(self.class_names)

    def calculate(
        self, y_true: np.ndarray, y_pred: np.ndarray, y_proba: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """Calculate all metrics.

        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Predicted probabilities (optional)

        Returns:
            Dictionary of metrics
        """
        if not len(y_true):
            raise ValueError("Cannot evaluate an empty split.")
        indices = list(range(self.num_classes))
        metrics = {"accuracy": float(accuracy_score(y_true, y_pred))}
        for name, func in (
            ("precision", precision_score),
            ("recall", recall_score),
            ("f1", f1_score),
        ):
            for average in ("macro", "weighted"):
                score = func(y_true, y_pred, labels=indices, average=average, zero_division=0)
                metrics[f"{name}_{average}"] = float(score)
        metrics["cohen_kappa"] = (
            float(cohen_kappa_score(y_true, y_pred))
            if len(np.union1d(y_true, y_pred)) > 1
            else None
        )
        if y_proba is not None:
            if y_proba.shape != (len(y_true), self.num_classes) or not np.isfinite(y_proba).all():
                raise ValueError("Expected one finite score per class and sample.")
            correct = y_pred == y_true
            scores = y_proba.max(axis=1)
            # Equal-width bins, including probability one in the final bin.
            bins = np.minimum((scores * 15).astype(int), 14)
            gaps = np.bincount(bins, weights=scores - correct)
            metrics["ece"] = float(np.abs(gaps).sum() / len(scores))
            target_probs = y_proba[np.arange(len(scores)), y_true]
            metrics["nll"] = float(-np.log(np.clip(target_probs, 1e-15, 1)).mean())
            targets = np.eye(self.num_classes)[y_true]
            metrics["brier"] = float(np.square(y_proba - targets).sum(axis=1).mean())
            # Do not report a zero AUC when a class has no positives or negatives.
            if 1 < len(np.unique(y_true)) == self.num_classes:
                auc = [roc_auc_score(y_true == i, y_proba[:, i]) for i in indices]
                metrics["auc_macro"] = float(np.mean(auc))
                metrics["auc_weighted"] = float(np.average(auc, weights=targets.sum(axis=0)))
        return metrics

    def calculate_per_class(self, y_true, y_pred, y_proba=None):
        per_class = {}
        for i, name in enumerate(self.class_names):
            actual, predicted = y_true == i, y_pred == i
            stats = self.calculate_healthcare_metrics(y_true, y_pred, positive_class=i)
            stats.update(
                support=int(actual.sum()),
                precision=float(stats["ppv"]),
                recall=float(stats["sensitivity"]),
                f1=float(f1_score(actual, predicted, zero_division=0)),
            )
            if y_proba is not None:
                stats["auc"] = (
                    float(roc_auc_score(actual, y_proba[:, i]))
                    if 0 < actual.sum() < len(actual)
                    else None
                )
            per_class[name] = stats
        return per_class

    def calculate_healthcare_metrics(
        self, y_true: np.ndarray, y_pred: np.ndarray, positive_class: int = 0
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

        tn = int(np.sum((y_true_binary == 0) & (y_pred_binary == 0)))
        fp = int(np.sum((y_true_binary == 0) & (y_pred_binary == 1)))
        fn = int(np.sum((y_true_binary == 1) & (y_pred_binary == 0)))
        tp = int(np.sum((y_true_binary == 1) & (y_pred_binary == 1)))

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

    def get_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        """Get confusion matrix."""
        return confusion_matrix(y_true, y_pred, labels=range(self.num_classes))

    def get_classification_report(self, y_true: np.ndarray, y_pred: np.ndarray) -> str:
        """Get sklearn classification report."""
        return classification_report(
            y_true,
            y_pred,
            labels=range(self.num_classes),
            zero_division=0,
            target_names=self.class_names,
            digits=4,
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
            f"Cohen's Kappa:    {metrics['cohen_kappa']}",
        ]

        if 'auc_macro' in metrics:
            lines.append(f"AUC-ROC (macro):  {metrics['auc_macro']:.4f}")

        lines.append("=" * 50)

        return "\n".join(lines)


def calculate_sensitivity_specificity(
    y_true: np.ndarray, y_pred: np.ndarray, class_index: int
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

    tp = int(np.sum((y_true_binary == 1) & (y_pred_binary == 1)))
    tn = int(np.sum((y_true_binary == 0) & (y_pred_binary == 0)))
    fp = int(np.sum((y_true_binary == 0) & (y_pred_binary == 1)))
    fn = int(np.sum((y_true_binary == 1) & (y_pred_binary == 0)))

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return sensitivity, specificity


def calculate_bootstrap_confidence_interval(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_func,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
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


def grouped_intervals(y_true, y_pred, groups, class_names, *, seed=42, draws=1000, baseline=None):
    """Percentile intervals for image-level metrics, resampling entire groups.

    Every view of each sampled lesion is included together. These intervals
    quantify sampling variation for a fixed model. If provided, baseline
    predictions must correspond to the same ordered examples. Subtract scores
    within each bootstrap draw to estimate uncertainty in the paired change.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if not len(y_true) or len(groups) != len(y_true) or y_pred.shape != y_true.shape:
        raise ValueError("Each prediction needs exactly one group and label.")
    if draws < 2 or not all(groups):
        raise ValueError("At least two draws and complete group IDs are required.")
    unique, inverse = np.unique(groups, return_inverse=True)
    n = len(class_names)

    def group_counts(predictions):
        predictions = np.asarray(predictions)
        if predictions.shape != y_true.shape:
            raise ValueError("Baseline predictions must match the number of labels.")
        counts = np.zeros((len(unique), n, n), dtype=np.int64)
        np.add.at(counts, (inverse, y_true, predictions), 1)
        return counts

    def scores(matrix):
        tp = matrix.diagonal()
        support = matrix.sum(axis=1)
        accuracy = tp.sum() / matrix.sum()
        f1 = (2 * tp / np.maximum(1, support + matrix.sum(axis=0))).mean()
        recall = np.divide(tp, support, where=support > 0, out=np.full(n, np.nan))
        return np.r_[accuracy, f1, recall]

    by_group = group_counts(y_pred)
    rng = np.random.default_rng(seed)
    values = np.empty((draws, n + 2))
    if baseline is not None:
        reference = group_counts(baseline)
        changes = np.empty_like(values)
    for i in range(draws):
        sampled = rng.integers(len(unique), size=len(unique))
        values[i] = scores(by_group[sampled].sum(axis=0))
        if baseline is not None:
            changes[i] = values[i] - scores(reference[sampled].sum(axis=0))

    def limits(column):
        valid = column[np.isfinite(column)]
        return np.quantile(valid, [0.025, 0.975]).tolist() if len(valid) else None

    def summarize(samples):
        return {
            "accuracy": limits(samples[:, 0]),
            "f1_macro": limits(samples[:, 1]),
            "recall": {name: limits(samples[:, i + 2]) for i, name in enumerate(class_names)},
        }

    result = {
        "groups": len(unique),
        "draws": draws,
        "seed": seed,
        "confidence": 0.95,
        **summarize(values),
    }
    if baseline is not None:
        result["paired_change"] = summarize(changes)
    return result
