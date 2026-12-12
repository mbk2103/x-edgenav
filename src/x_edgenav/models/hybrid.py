"""Hybrid CNN-ViT semantic segmentation wrapper (Apple DeepLabV3-MobileViT-Small)."""

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import MobileViTForSemanticSegmentation

from .base import BaseSegmentationModel
from .registry import ModelRegistry


@ModelRegistry.register("DeepLabV3_MobileViT_Small")
class MobileViTSegmentationModel(BaseSegmentationModel):
    """Hybrid MobileViT-Small encoder with a DeepLabV3 ASPP segmentation head."""

    paradigm = "hybrid"
    requires_hf_token = True

    def __init__(self, num_classes: int, hf_token: Optional[str] = None):
        super().__init__()
        self.model = MobileViTForSemanticSegmentation.from_pretrained(
            "apple/deeplabv3-mobilevit-small",
            num_labels=num_classes,
            ignore_mismatched_sizes=True,
            token=hf_token,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = self.model(pixel_values=x)
        return F.interpolate(outputs.logits, size=x.shape[-2:], mode="bilinear", align_corners=False)

    def xai_target_layer(self) -> nn.Module:
        return self.model.segmentation_head.aspp
