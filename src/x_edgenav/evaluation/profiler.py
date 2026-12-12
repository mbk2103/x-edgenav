"""Hardware latency/FPS/FLOPs profiler and environment hardware report generator."""

import copy
from dataclasses import dataclass
import os
import platform
import subprocess
import time
from typing import Tuple
import torch
import torch.nn as nn
from thop import profile


@dataclass
class BenchmarkMetrics:
    """Structured edge-benchmark measurements for one model."""

    model_name: str
    params_m: float
    flops_g: float
    latency_ms: float
    fps: float
    pixel_acc: float
    miou: float

    def to_record(self) -> dict:
        """Format metrics as a human-readable summary row."""
        return {
            "Model": self.model_name,
            "Params (M)": f"{self.params_m:.2f}",
            "FLOPs (G)": f"{self.flops_g:.2f}",
            "Latency (ms)": f"{self.latency_ms:.2f}",
            "FPS": f"{self.fps:.1f}",
            "Pixel Acc (%)": f"{self.pixel_acc:.2f}",
            "mIoU (%)": f"{self.miou:.2f}",
        }


class HardwareProfiler:
    """Profiles GFLOPs (on a deepcopy to avoid mutating weights), latency (ms), and FPS."""

    @staticmethod
    def benchmark(
        model: nn.Module,
        input_shape: Tuple[int, int, int, int],
        device: str,
        warmup_runs: int = 10,
        runs: int = 40,
    ) -> Tuple[float, float, float]:
        model = model.to(device).eval()
        dummy = torch.randn(*input_shape, device=device)

        gflops = 0.0
        try:
            model_copy = copy.deepcopy(model).to(device).eval()
            flops, _ = profile(model_copy, inputs=(dummy,), verbose=False)
            gflops = flops / 1e9
            del model_copy
        except Exception as exc:
            print(f"[PROFILER] GFLOPs calculation skipped: {exc}")

        with torch.no_grad():
            for _ in range(warmup_runs):
                _ = model(dummy)

        if device == "cuda":
            starter = torch.cuda.Event(enable_timing=True)
            ender = torch.cuda.Event(enable_timing=True)
            starter.record()
            with torch.no_grad():
                for _ in range(runs):
                    _ = model(dummy)
            ender.record()
            torch.cuda.synchronize()
            total_ms = starter.elapsed_time(ender)
        else:
            t0 = time.perf_counter()
            with torch.no_grad():
                for _ in range(runs):
                    _ = model(dummy)
            total_ms = (time.perf_counter() - t0) * 1000.0

        latency_ms = total_ms / runs
        fps = 1000.0 / latency_ms
        return gflops, latency_ms, fps


class HardwareReporter:
    """Collects GPU, CPU, RAM, PyTorch, and nvidia-smi details into hardware_info.txt."""

    @staticmethod
    def save(save_dir: str) -> str:
        os.makedirs(save_dir, exist_ok=True)
        lines = [
            "=== X-EDGENAV HARDWARE AND ENVIRONMENT REPORT ===",
            f"OS                 : {platform.platform()}",
            f"Python             : {platform.python_version()}",
            f"PyTorch            : {torch.__version__}",
            f"CUDA Available     : {torch.cuda.is_available()}",
            f"CUDA Version       : {torch.version.cuda}",
            f"cuDNN Version      : {torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else 'N/A'}",
            f"CPU Cores          : {os.cpu_count()}",
            f"Processor          : {platform.processor()}",
        ]

        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as mf:
                for ml in mf:
                    if ml.startswith("MemTotal:"):
                        ram_gb = int(ml.split()[1]) / (1024**2)
                        lines.append(f"Total RAM          : {ram_gb:.2f} GB")
                        break
        except Exception:
            pass

        if torch.cuda.is_available():
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                vram_gb = props.total_memory / (1024**3)
                lines.append(
                    f"GPU [{idx}]            : {props.name} | VRAM: {vram_gb:.2f} GB | "
                    f"CC: {props.major}.{props.minor} | SMs: {props.multi_processor_count}"
                )

        try:
            smi = subprocess.check_output(["nvidia-smi"], text=True)
            lines.append("\n=== nvidia-smi ===\n" + smi)
        except Exception as exc:
            lines.append(f"\n[nvidia-smi unavailable: {exc}]")

        out_path = os.path.join(save_dir, "hardware_info.txt")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        return out_path
