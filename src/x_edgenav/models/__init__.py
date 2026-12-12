"""Segmentation model registry and built-in model wrappers."""

from .registry import ModelRegistry

__all__ = ["ModelRegistry"]

try:
    from .base import BaseSegmentationModel
    from .cnn import DeepLabV3PlusModel, FPNEfficientNetModel
    from .hybrid import MobileViTSegmentationModel
    from .transformer import SegFormerModel

    __all__.extend([
        "BaseSegmentationModel",
        "DeepLabV3PlusModel",
        "FPNEfficientNetModel",
        "MobileViTSegmentationModel",
        "SegFormerModel",
    ])
except ImportError:
    pass
