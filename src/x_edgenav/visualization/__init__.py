"""Visualization and LaTeX table utilities."""

try:
    from .plots import PublicationVisualizer

    __all__ = ["PublicationVisualizer"]
except ImportError:
    __all__ = []
