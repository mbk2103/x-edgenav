"""Abstract base contract for all semantic segmentation architectures."""

from abc import ABC, abstractmethod
from typing import Optional
import torch
import torch.nn as nn


class BaseSegmentationModel(nn.Module, ABC):
    """LSP-compliant interface ensuring uniform forward pass, parameter count, and XAI metadata."""

    paradigm: str = "generic"

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw class logits with spatial shape matching input (B, num_classes, H, W)."""

    def get_parameter_count(self) -> float:
        """Return trainable parameter count in millions (M)."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad) / 1e6

    def xai_target_layer(self) -> Optional[nn.Module]:
        """Return target layer for Grad-CAM, or None if attention-based XAI applies."""
        return None
