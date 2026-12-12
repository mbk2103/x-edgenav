"""Semantic segmentation metric abstractions and confusion-matrix evaluator."""

from abc import ABC, abstractmethod
from typing import Any, Tuple
import numpy as np


def _to_numpy(tensor_or_array: Any) -> np.ndarray:
    if hasattr(tensor_or_array, "detach"):
        return tensor_or_array.detach().cpu().numpy()
    return np.asarray(tensor_or_array)


class BaseEvaluator(ABC):
    """ISP-focused contract for segmentation metric accumulators."""

    @abstractmethod
    def reset(self) -> None:
        """Clear accumulated statistics."""

    @abstractmethod
    def update(self, preds: Any, targets: Any) -> None:
        """Accumulate a batch of model logits/predictions and ground-truth masks."""

    @abstractmethod
    def compute(self) -> Tuple[float, float, np.ndarray]:
        """Return (mIoU %, pixel_accuracy %, per_class_iou %)."""


class SemanticConfusionEvaluator(BaseEvaluator):
    """Computes mIoU, overall pixel accuracy, and per-class IoU via a confusion matrix."""

    def __init__(self, num_classes: int, ignore_index: int = 0):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.confusion_matrix = np.zeros((num_classes, num_classes), dtype=np.int64)

    def reset(self) -> None:
        self.confusion_matrix.fill(0)

    def update(self, preds: Any, targets: Any) -> None:
        preds_np = _to_numpy(preds)
        if preds_np.ndim == 4:
            preds_np = np.argmax(preds_np, axis=1)
        targets_np = _to_numpy(targets)

        valid_mask = targets_np != self.ignore_index
        targets_flat = targets_np[valid_mask].astype(np.int64)
        preds_flat = preds_np[valid_mask].astype(np.int64)

        indices = self.num_classes * targets_flat + preds_flat
        counts = np.bincount(indices, minlength=self.num_classes**2)
        self.confusion_matrix += counts.reshape((self.num_classes, self.num_classes))

    def compute(self) -> Tuple[float, float, np.ndarray]:
        intersection = np.diag(self.confusion_matrix)
        gt_set = self.confusion_matrix.sum(axis=1)
        pred_set = self.confusion_matrix.sum(axis=0)
        union = gt_set + pred_set - intersection

        per_class_iou = np.zeros(self.num_classes, dtype=np.float64)
        valid = union > 0
        per_class_iou[valid] = (intersection[valid] / union[valid]) * 100.0

        eval_mask = valid & (np.arange(self.num_classes) != self.ignore_index)
        miou = float(np.mean(per_class_iou[eval_mask])) if np.any(eval_mask) else 0.0

        total_valid_pixels = gt_set.sum()
        pixel_acc = (
            float(intersection.sum() / total_valid_pixels * 100.0)
            if total_valid_pixels > 0
            else 0.0
        )
        return miou, pixel_acc, per_class_iou
