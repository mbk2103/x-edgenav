"""Segmentation loss modules."""

try:
    from .segmentation import (
        BaseSegmentationLoss,
        BatchPresentDiceLoss,
        ComboSegmentationLoss,
    )

    __all__ = [
        "BaseSegmentationLoss",
        "BatchPresentDiceLoss",
        "ComboSegmentationLoss",
    ]
except ImportError:
    __all__ = []
