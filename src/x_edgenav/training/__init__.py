"""Training engine and callback utilities."""

from .callbacks import EarlyStopping

__all__ = ["EarlyStopping"]

try:
    from .callbacks import CheckpointManager
    from .engine import TrainingEngine

    __all__.extend(["CheckpointManager", "TrainingEngine"])
except ImportError:
    pass
