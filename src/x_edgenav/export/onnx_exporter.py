"""ONNX model exporter for edge deployment."""

import os
from typing import Tuple
import torch
import torch.nn as nn


class ONNXExporter:
    """Exports trained PyTorch segmentation models to ONNX opset 17."""

    @staticmethod
    def export(
        model: nn.Module,
        save_path: str,
        input_shape: Tuple[int, int, int, int] = (1, 3, 512, 512),
        opset_version: int = 17,
    ) -> float:
        """Export `model` on CPU with dynamic batch axes; return file size in MB."""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        model_cpu = model.to("cpu").eval()
        dummy = torch.randn(*input_shape, device="cpu")

        torch.onnx.export(
            model_cpu,
            dummy,
            save_path,
            opset_version=opset_version,
            dynamo=False,
            input_names=["input_tensor"],
            output_names=["output_logits"],
            dynamic_axes={"input_tensor": {0: "batch"}, "output_logits": {0: "batch"}},
        )
        size_mb = os.path.getsize(save_path) / (1024**2)
        print(f"[EXPORT] Saved {save_path} ({size_mb:.2f} MB)")
        return size_mb
