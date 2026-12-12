"""Evaluation metrics and hardware profiling utilities."""

from .metrics import BaseEvaluator, SemanticConfusionEvaluator

__all__ = ["BaseEvaluator", "SemanticConfusionEvaluator"]

try:
    from .profiler import BenchmarkMetrics, HardwareProfiler, HardwareReporter

    __all__.extend(["BenchmarkMetrics", "HardwareProfiler", "HardwareReporter"])
except ImportError:
    pass
