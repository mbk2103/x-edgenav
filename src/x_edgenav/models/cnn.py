"""Pure CNN semantic segmentation wrappers (DeepLabV3+ MobileNetV2 & FPN EfficientNet-B0)."""

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn

from .base import BaseSegmentationModel
from .registry import ModelRegistry


@ModelRegistry.register("DeepLabV3Plus_MobileNetV2")
class DeepLabV3PlusModel(BaseSegmentationModel):
    """DeepLabV3+ with a lightweight MobileNetV2 backbone."""

    paradigm = "cnn"
    requires_hf_token = False

    def __init__(self, num_classes: int):
        super().__init__()
        self.model = smp.DeepLabV3Plus(
            encoder_name="mobilenet_v2",
            encoder_weights="imagenet",
            in_channels=3,
            classes=num_classes,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def xai_target_layer(self) -> nn.Module:
        return self.model.decoder


@ModelRegistry.register("FPN_EfficientNetB0")
class FPNEfficientNetModel(BaseSegmentationModel):
    """Feature Pyramid Network (FPN) with an EfficientNet-B0 backbone."""

    paradigm = "cnn"
    requires_hf_token = False

    def __init__(self, num_classes: int):
        super().__init__()
        self.model = smp.FPN(
            encoder_name="efficientnet-b0",
            encoder_weights="imagenet",
            in_channels=3,
            classes=num_classes,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def xai_target_layer(self) -> nn.Module:
        return self.model.decoder
