"""Segmentation loss abstractions and batch-present hybrid Dice+CE losses."""

from abc import ABC, abstractmethod
import torch
import torch.nn as nn
import torch.nn.functional as F


class BaseSegmentationLoss(nn.Module, ABC):
    """Abstract contract for semantic segmentation loss functions."""

    @abstractmethod
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute scalar loss from logits (B, C, H, W) and targets (B, H, W)."""


class BatchPresentDiceLoss(BaseSegmentationLoss):
    """Multi-class Dice loss averaged strictly over classes present in the current batch."""

    def __init__(self, num_classes: int, ignore_index: int = 0, smooth: float = 1e-6):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=1)
        targets_one_hot = (
            F.one_hot(targets.clamp(min=0, max=self.num_classes - 1), num_classes=self.num_classes)
            .permute(0, 3, 1, 2)
            .float()
        )

        valid_mask = (targets != self.ignore_index).unsqueeze(1).float()
        probs = probs * valid_mask
        targets_one_hot = targets_one_hot * valid_mask

        dims = (0, 2, 3)
        intersection = torch.sum(probs * targets_one_hot, dims)
        cardinality = torch.sum(probs + targets_one_hot, dims)
        dice_score = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)

        gt_present = torch.sum(targets_one_hot, dims) > 0
        if 0 <= self.ignore_index < self.num_classes:
            gt_present[self.ignore_index] = False

        if torch.any(gt_present):
            return 1.0 - torch.mean(dice_score[gt_present])
        return logits.sum() * 0.0


class ComboSegmentationLoss(BaseSegmentationLoss):
    """Combines label-smoothed Cross-Entropy and BatchPresentDiceLoss."""

    def __init__(
        self,
        num_classes: int,
        ignore_index: int = 0,
        label_smoothing: float = 0.05,
        ce_weight: float = 0.6,
        dice_weight: float = 0.4,
    ):
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=ignore_index, label_smoothing=label_smoothing)
        self.dice_loss = BatchPresentDiceLoss(num_classes=num_classes, ignore_index=ignore_index)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.ce_weight * self.ce_loss(logits, targets) + self.dice_weight * self.dice_loss(logits, targets)
