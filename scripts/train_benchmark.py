"""Entry script for training, hardware profiling, ONNX export, and XAI evaluation."""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from x_edgenav.cli import main  # noqa: E402

if __name__ == "__main__":
    main(["--mode", "train", *sys.argv[1:]])
