"""Data loading, color mapping, augmentation, and scene-splitting utilities."""

from .palette import CLASS_NAMES, FastColorMapper, RUGD_PALETTE
from .splitter import RUGDSceneSplitter

__all__ = [
    "CLASS_NAMES",
    "RUGD_PALETTE",
    "FastColorMapper",
    "RUGDSceneSplitter",
]

try:
    from .dataset import RUGDDataset
    from .transforms import AugmentationBuilder

    __all__.extend(["AugmentationBuilder", "RUGDDataset"])
except ImportError:
    # Allows pure-NumPy palette and splitter imports in lightweight environments.
    pass
