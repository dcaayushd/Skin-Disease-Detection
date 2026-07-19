"""Shared image preprocessing, batched scoring and optional Grad-CAM."""

import json
from pathlib import Path
from threading import Lock

import torch
from PIL import Image, ImageOps

from ..data.dataset import SkinDiseaseDataset
from ..data.transforms import get_transforms
from ..models.attribution import explain_views
from ..models.review import candidate_mask
from ..models.views import DEFAULT_THRESHOLD, score_views, view_logits
from ..models.runtime import load_checkpoint, model_summary, resolve_device
from .quality import flatten_alpha


def _threshold(value):
    if not 0 <= value <= 1:
        raise ValueError("Threshold must be between zero and one.")
    return float(value)


class SkinDiseasePredictor:
    CLASS_NAMES = SkinDiseaseDataset.DEFAULT_CLASS_NAMES

    def __init__(
        self,
        model_path,
        device="auto",
        model_type="resnet50",
        num_classes=7,
        image_size=(224, 224),
        threshold=DEFAULT_THRESHOLD,
        class_names=None,
        *,
        config=None,
    ):
        self.device = resolve_device(device)
        self.model_path = str(model_path)
        self.threshold = _threshold(threshold)
        self._lock = Lock()
        defaults = config or {
            "model": {"architecture": model_type},
            "data": {"classes": class_names, "num_classes": num_classes, "image_size": image_size},
        }
        self.model = load_checkpoint(model_path, self.device, defaults)
        self.num_classes = self.model.num_classes
        self.class_names = self.model.class_names
        self.image_size = self.model.image_size
        self.transform = get_transforms(self.image_size, "test", self.model.mean, self.model.std)

    def preprocess(self, image):
        return self.transform(flatten_alpha(ImageOps.exif_transpose(image)))

    def preprocess_path(self, path):
        with Image.open(path) as image:
            return self.preprocess(image)

    def predict(self, image_path, *, threshold=None):
        return self.predict_from_tensor(self.preprocess_path(image_path), threshold=threshold)

    def predict_batch(self, image_paths, batch_size=32, *, threshold=None):
        if batch_size < 1:
            raise ValueError("Batch size must be positive.")
        results = []
        for start in range(0, len(image_paths), batch_size):
            tensors = [self.preprocess_path(p) for p in image_paths[start : start + batch_size]]
            results.extend(self.predict_tensors(torch.stack(tensors), threshold=threshold))
        return results

    def predict_from_pil(self, image, *, threshold=None, explain=False, explain_all=False):
        tensor = self.preprocess(image)
        if not (explain or explain_all):
            return self.predict_from_tensor(tensor, threshold=threshold)
        with self._lock:
            views, cam = explain_views(
                self.model, tensor.unsqueeze(0).to(self.device), all_classes=explain_all
            )
        result = self._scores(views, threshold)[0]

        def encode(grid):
            pixels = (grid * 255).round().byte()
            return pixels.tolist() if pixels.any() else None

        if explain_all:
            result["heatmaps"] = dict(zip(self.class_names, map(encode, cam)))
            result["heatmap"] = result["heatmaps"][result["class"]]
        else:
            result["heatmap"] = encode(cam)
        return result

    def predict_from_tensor(self, tensor, *, threshold=None):
        """Return one dictionary for a single image or a list for a full batch."""
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)
        results = self.predict_tensors(tensor, threshold=threshold)
        return results[0] if len(results) == 1 else results

    @torch.inference_mode()
    def predict_tensors(self, tensors, *, threshold=None):
        if tensors.ndim != 4 or tensors.shape[1] != 3 or tensors.shape[0] < 1:
            raise ValueError("Expected a nonempty N x 3 x H x W tensor.")
        # The same model can also have temporary Grad-CAM hooks.
        with self._lock:
            views = view_logits(self.model, tensors.to(self.device))
        return self._scores(views, threshold)

    def _scores(self, views, threshold):
        cutoff = self.threshold if threshold is None else _threshold(threshold)
        probabilities, votes, low, disagreement = score_views(views, self.model.temperature, cutoff)
        policy = self.model.review_policy
        mask = candidate_mask(probabilities, policy) if policy else None
        results = []
        for i, row in enumerate(probabilities):
            index = int(row.argmax())
            score = float(row[index])
            reasons = []
            if low[i]:
                reasons.append("low_score")
            if disagreement[i]:
                reasons.append("view_disagreement")
            candidates = [self.class_names[index]]
            if mask is not None:
                candidates.extend(
                    self.class_names[j]
                    for j in row.argsort(descending=True).tolist()
                    if j != index and mask[i, j]
                )
                if len(candidates) > 1:
                    reasons.append("multiple_candidates")
            results.append(
                {
                    "class": self.class_names[index],
                    "class_id": index,
                    "confidence": score,
                    "probability": score,
                    "probabilities": dict(zip(self.class_names, row.tolist())),
                    "threshold": cutoff,
                    "threshold_met": not bool(low[i]),
                    "view_predictions": [self.class_names[v] for v in votes[i].tolist()],
                    "review_reasons": reasons,
                    "candidates": candidates,
                }
            )
        return results

    @staticmethod
    def _top_k(result, k):
        if k < 1:
            raise ValueError("k must be positive.")
        scores = list(result["probabilities"].items())
        order = sorted(range(len(scores)), key=lambda i: scores[i][1], reverse=True)
        return [
            {"class": scores[i][0], "class_id": i, "confidence": scores[i][1]} for i in order[:k]
        ]

    def get_top_k_predictions(self, image_path, k=3):
        return self._top_k(self.predict(image_path), k)

    def get_top_k_predictions_from_pil(self, image, k=3):
        return self._top_k(self.predict_from_pil(image), k)

    def set_threshold(self, threshold):
        """Set a default for standalone use. HTTP requests pass their own threshold."""
        self.threshold = _threshold(threshold)

    def get_model_info(self):
        return dict(model_summary(self.model), device=self.device)


class BatchPredictor:
    """Score valid files in bounded batches and preserve individual read failures."""

    def __init__(self, predictor, batch_size=32):
        if batch_size < 1:
            raise ValueError("Batch size must be positive.")
        self.predictor = predictor
        self.batch_size = batch_size

    def predict_directory(self, directory, extensions=SkinDiseaseDataset.IMAGE_EXTENSIONS):
        paths = sorted(
            p for p in Path(directory).iterdir() if p.is_file() and p.suffix.lower() in extensions
        )
        results = {}
        for start in range(0, len(paths), self.batch_size):
            valid, tensors = [], []
            for path in paths[start : start + self.batch_size]:
                results[path.name] = None
                try:
                    tensors.append(self.predictor.preprocess_path(path))
                    valid.append(path.name)
                except (ValueError, OSError, Image.DecompressionBombError) as exc:
                    results[path.name] = {"error": str(exc)}
            if valid:
                results.update(zip(valid, self.predictor.predict_tensors(torch.stack(tensors))))
        return results

    def save_predictions(self, results, output_path):
        Path(output_path).write_text(json.dumps(results, indent=2))


def load_predictor_from_config(config_path, model_path, device="auto"):
    import yaml

    config = yaml.safe_load(Path(config_path).read_text())
    return SkinDiseasePredictor(model_path, device=device, config=config)
