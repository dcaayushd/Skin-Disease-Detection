"""Visualization Utilities for Model Evaluation"""

from typing import Optional, List, Tuple
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from ..labels import CLASS_NAMES
from ..models.attribution import grad_cam
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score

sns.set_style('whitegrid')


COLORS = plt.cm.tab10(np.linspace(0, 1, 10))


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Optional[List[str]] = None,
    save_path: Optional[str] = None,
    normalize: bool = False,
    figsize: Tuple[int, int] = (10, 8)
) -> plt.Figure:
    """Plot confusion matrix heatmap.

    Args:
        cm: Confusion matrix
        class_names: List of class names
        save_path: Path to save figure
        normalize: Whether to normalize values
        figsize: Figure size

    Returns:
        Matplotlib figure
    """
    if class_names is None:
        class_names = CLASS_NAMES

    if normalize:
        row_sums = cm.sum(axis=1)[:, np.newaxis]
        cm = np.divide(cm.astype('float'), row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)

    fig, ax = plt.subplots(figsize=figsize)

    sns.heatmap(
        cm,
        annot=True,
        fmt='.2f' if normalize else 'd',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={'label': 'Count'},
        ax=ax
    )

    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_title('Confusion Matrix' + (' (Normalized)' if normalize else ''), fontsize=14)

    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")

    return fig


def plot_roc_curves(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    class_names: Optional[List[str]] = None,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 8)
) -> plt.Figure:
    """Plot ROC curves for each class.

    Args:
        y_true: True labels
        y_proba: Predicted probabilities
        class_names: List of class names
        save_path: Path to save figure
        figsize: Figure size

    Returns:
        Matplotlib figure
    """
    if class_names is None:
        class_names = CLASS_NAMES

    n_classes = y_proba.shape[1]

    fig, ax = plt.subplots(figsize=figsize)

    for i in range(n_classes):
        y_true_binary = (y_true == i).astype(int)

        if len(np.unique(y_true_binary)) < 2:
            continue

        fpr, tpr, _ = roc_curve(y_true_binary, y_proba[:, i])
        roc_auc = auc(fpr, tpr)

        ax.plot(
            fpr, tpr,
            color=COLORS[i % len(COLORS)],
            lw=2,
            label=f'{class_names[i]} (AUC = {roc_auc:.3f})'
        )

    ax.plot([0, 1], [0, 1], 'k--', lw=2, label='Random')

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curves (One-vs-Rest)', fontsize=14)
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"ROC curves saved to {save_path}")

    return fig


def plot_precision_recall(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    class_names: Optional[List[str]] = None,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 8)
) -> plt.Figure:
    """Plot Precision-Recall curves for each class.

    Args:
        y_true: True labels
        y_proba: Predicted probabilities
        class_names: List of class names
        save_path: Path to save figure
        figsize: Figure size

    Returns:
        Matplotlib figure
    """
    if class_names is None:
        class_names = CLASS_NAMES

    n_classes = y_proba.shape[1]

    fig, ax = plt.subplots(figsize=figsize)

    for i in range(n_classes):
        y_true_binary = (y_true == i).astype(int)

        if len(np.unique(y_true_binary)) < 2:
            continue

        precision, recall, _ = precision_recall_curve(y_true_binary, y_proba[:, i])
        ap = average_precision_score(y_true_binary, y_proba[:, i])

        ax.plot(
            recall, precision,
            color=COLORS[i % len(COLORS)],
            lw=2,
            label=f'{class_names[i]} (AP = {ap:.3f})'
        )

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('Recall', fontsize=12)
    ax.set_ylabel('Precision', fontsize=12)
    ax.set_title('Precision-Recall Curves', fontsize=14)
    ax.legend(loc='lower left', fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Precision-Recall curves saved to {save_path}")

    return fig


def plot_training_history(
    history: dict,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 10)
) -> plt.Figure:
    """Plot training history (loss and accuracy curves).

    Args:
        history: Training history dictionary
        save_path: Path to save figure
        figsize: Figure size

    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)

    epochs = range(1, len(history['train_loss']) + 1)

    axes[0, 0].plot(epochs, history['train_loss'], 'b-', label='Train')
    if 'val_loss' in history and history['val_loss']:
        axes[0, 0].plot(epochs, history['val_loss'], 'r-', label='Val')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training & Validation Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    axes[0, 1].plot(epochs, history['train_acc'], 'b-', label='Train')
    if 'val_acc' in history and history['val_acc']:
        axes[0, 1].plot(epochs, history['val_acc'], 'r-', label='Val')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy (%)')
    axes[0, 1].set_title('Training & Validation Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    if 'learning_rate' in history and history['learning_rate']:
        axes[1, 0].plot(epochs, history['learning_rate'], 'g-')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Learning Rate')
        axes[1, 0].set_title('Learning Rate Schedule')
        axes[1, 0].set_yscale('log')
        axes[1, 0].grid(True)

    if 'train_loss' in history and 'val_loss' in history:
        gaps = [t - v for t, v in zip(history['train_loss'], history['val_loss'])]
        axes[1, 1].plot(epochs, gaps, 'purple')
        axes[1, 1].axhline(y=0, color='k', linestyle='--', alpha=0.5)
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Generalization Gap')
        axes[1, 1].set_title('Train Loss - Val Loss')
        axes[1, 1].grid(True)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training history saved to {save_path}")

    return fig


class GradCAM:
    """Gradient-weighted Class Activation Mapping (Grad-CAM)."""

    def __init__(self, model, target_layer: Optional[str] = None):
        """Initialize Grad-CAM.

        Args:
            model: Model to visualize
            target_layer: Target convolutional layer name
        """
        self.model = model
        self.target_layer = target_layer

    def generate_cam(self, input_tensor: torch.Tensor, class_idx: Optional[int] = None) -> np.ndarray:
        """Upsample the same attribution grid returned by the prediction API."""
        self.model.eval()
        _, grid = grad_cam(self.model, input_tensor, class_idx, self.target_layer)
        return torch.nn.functional.interpolate(
            grid[None, None], size=input_tensor.shape[-2:], mode="bilinear", align_corners=False
        )[0, 0].numpy()


def plot_gradcam(
    image: np.ndarray,
    cam: np.ndarray,
    alpha: float = 0.5,
    save_path: Optional[str] = None
) -> plt.Figure:
    """Plot Grad-CAM visualization on image.

    Args:
        image: Original image (H, W, C)
        cam: Grad-CAM heatmap
        alpha: Overlay transparency
        save_path: Path to save figure

    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(image)
    axes[0].set_title('Original Image')
    axes[0].axis('off')

    axes[1].imshow(cam, cmap='jet')
    axes[1].set_title('Grad-CAM Heatmap')
    axes[1].axis('off')

    heatmap = plt.get_cmap("jet")(cam)[..., :3]
    rgb = image / 255.0 if image.dtype == np.uint8 else image
    overlay = np.clip((1 - alpha) * rgb + alpha * heatmap, 0, 1)

    axes[2].imshow(overlay)
    axes[2].set_title('Overlay')
    axes[2].axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Grad-CAM saved to {save_path}")

    return fig


def plot_class_distribution(
    class_counts: dict,
    class_names: Optional[List[str]] = None,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 6)
) -> plt.Figure:
    """Plot class distribution bar chart.

    Args:
        class_counts: Dictionary of class counts
        class_names: List of class names
        save_path: Path to save figure
        figsize: Figure size

    Returns:
        Matplotlib figure
    """
    if class_names is None:
        class_names = CLASS_NAMES

    counts = [class_counts.get(name, 0) for name in class_names]

    fig, ax = plt.subplots(figsize=figsize)

    bars = ax.bar(class_names, counts, color=COLORS[:len(class_names)])

    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{int(height)}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    ha='center', va='bottom', fontsize=10)

    ax.set_xlabel('Class')
    ax.set_ylabel('Count')
    ax.set_title('Class Distribution')
    plt.xticks(rotation=45, ha='right')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Class distribution saved to {save_path}")

    return fig
