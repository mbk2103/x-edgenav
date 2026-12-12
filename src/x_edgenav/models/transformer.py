"""Hierarchical Vision Transformer segmentation wrapper (SegFormer-B0)."""

from typing import Optional
import torch
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation

from .base import BaseSegmentationModel
from .registry import ModelRegistry


@ModelRegistry.register("SegFormer_B0")
class SegFormerModel(BaseSegmentationModel):
    """SegFormer-B0 initialized from ADE20K fine-tuned segmentation weights."""

    paradigm = "vit"
    requires_hf_token = True

    def __init__(self, num_classes: int, hf_token: Optional[str] = None):
        super().__init__()
        self.model = SegformerForSemanticSegmentation.from_pretrained(
            "nvidia/segformer-b0-finetuned-ade-512-512",
            num_labels=num_classes,
            ignore_mismatched_sizes=True,
            token=hf_token,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = self.model(pixel_values=x)
        return F.interpolate(outputs.logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
