"""Evaluation module for Skin Disease Detection"""

from .metrics import MetricsCalculator
from .evaluator import ModelEvaluator

__all__ = [
    'MetricsCalculator',
    'ModelEvaluator',
    'plot_confusion_matrix',
    'plot_roc_curves',
    'plot_precision_recall'
]


def __getattr__(name):
    """Lazily import plotting utilities to avoid importing cv2/matplotlib unless needed."""
    if name in {'plot_confusion_matrix', 'plot_roc_curves', 'plot_precision_recall'}:
        from . import visualization
        return getattr(visualization, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
