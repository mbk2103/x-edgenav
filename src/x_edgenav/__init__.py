"""X-EdgeNav: Explainable and lightweight semantic segmentation benchmark."""

from .config import DataConfig, ExperimentConfig, OutputConfig, TrainingConfig

__version__ = "0.1.0"
__all__ = [
    "DataConfig",
    "TrainingConfig",
    "OutputConfig",
    "ExperimentConfig",
]

try:
    from .pipeline import BenchmarkOrchestrator

    __all__.append("BenchmarkOrchestrator")
except ImportError:
    pass
