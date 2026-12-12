"""DIP-based end-to-end benchmark orchestrator for X-EdgeNav."""

import gc
import os
import random
from typing import Dict, List
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .config import ExperimentConfig
from .data.dataset import RUGDDataset
from .data.palette import CLASS_NAMES
from .data.splitter import RUGDSceneSplitter
from .evaluation.profiler import BenchmarkMetrics, HardwareProfiler, HardwareReporter
from .explainability.explainers import XAIRunner
from .export.onnx_exporter import ONNXExporter
from .models.registry import ModelRegistry
from .training.engine import TrainingEngine
from .visualization.plots import PublicationVisualizer


class BenchmarkOrchestrator:
    """Coordinates dataset splitting, model training, profiling, ONNX export, plots, and XAI."""

    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.device = config.training.resolve_device()

    @staticmethod
    def set_seed(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _build_dataloaders(self):
        splitter = RUGDSceneSplitter(search_dirs=self.config.data.search_dirs)
        tr_imgs, tr_masks, va_imgs, va_masks = splitter.resolve_splits(
            max_samples=self.config.data.max_samples,
            val_ratio=self.config.data.val_ratio,
        )
        train_ds = RUGDDataset(tr_imgs, tr_masks, image_size=self.config.data.image_size, is_train=True)
        val_ds = RUGDDataset(va_imgs, va_masks, image_size=self.config.data.image_size, is_train=False)

        nw = self.config.training.num_workers
        train_loader = DataLoader(
            train_ds,
            batch_size=self.config.training.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=nw,
            pin_memory=(self.device == "cuda"),
            persistent_workers=(nw > 0),
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=self.config.training.batch_size,
            shuffle=False,
            num_workers=nw,
            pin_memory=(self.device == "cuda"),
            persistent_workers=(nw > 0),
        )
        return train_ds, val_ds, train_loader, val_loader

    def run_all(self) -> pd.DataFrame:
        """Execute full training, hardware profiling, ONNX export, figures, and XAI."""
        self.set_seed(self.config.training.seed)
        os.makedirs(self.config.output.save_dir, exist_ok=True)
        os.makedirs(self.config.output.fig_dir, exist_ok=True)
        HardwareReporter.save(self.config.output.save_dir)

        _, val_ds, train_loader, val_loader = self._build_dataloaders()
        dummy_shape = (1, 3, self.config.data.image_size[0], self.config.data.image_size[1])

        records: List[dict] = []
        histories: Dict[str, Dict[str, list]] = {}
        class_ious: Dict[str, np.ndarray] = {}

        for model_name in self.config.target_models:
            model = ModelRegistry.create(
                model_name,
                num_classes=self.config.data.num_classes,
                hf_token=self.config.hf_token,
            )
            engine = TrainingEngine(
                model_name=model_name,
                model=model,
                train_cfg=self.config.training,
                num_classes=self.config.data.num_classes,
                ignore_index=self.config.data.ignore_index,
                save_dir=self.config.output.save_dir,
                train_loader=train_loader,
                val_loader=val_loader,
            )
            best_miou, best_pacc, per_class_iou, history = engine.run()

            params_m = model.get_parameter_count()
            gflops, latency_ms, fps = HardwareProfiler.benchmark(model, dummy_shape, self.device)
            metrics = BenchmarkMetrics(
                model_name=model_name,
                params_m=params_m,
                flops_g=gflops,
                latency_ms=latency_ms,
                fps=fps,
                pixel_acc=best_pacc,
                miou=best_miou,
            )
            records.append(metrics.to_record())
            histories[model_name] = history
            class_ious[model_name] = per_class_iou

            pd.DataFrame(records).to_csv(
                os.path.join(self.config.output.save_dir, "x_edgenav_benchmark.csv"),
                index=False,
            )
            ONNXExporter.export(
                model,
                os.path.join(self.config.output.save_dir, f"{model_name}.onnx"),
                input_shape=dummy_shape,
            )

            del model, engine
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        df_results = pd.DataFrame(records)
        per_cls_df = pd.DataFrame({"Class": CLASS_NAMES[1:]})
        for m_name, ious in class_ious.items():
            per_cls_df[m_name] = [round(float(ious[i]), 2) for i in range(1, len(CLASS_NAMES))]
        per_cls_df.to_csv(os.path.join(self.config.output.save_dir, "per_class_iou.csv"), index=False)

        PublicationVisualizer.save_latex_table(records, self.config.output.save_dir)
        PublicationVisualizer.plot_all(df_results, histories, class_ious, self.config.output.fig_dir)

        XAIRunner().generate_comparative_figures(
            val_dataset=val_ds,
            model_names=self.config.target_models,
            num_classes=self.config.data.num_classes,
            save_dir=self.config.output.save_dir,
            fig_dir=self.config.output.fig_dir,
            device=self.device,
            num_samples=self.config.output.xai_num_samples,
            hf_token=self.config.hf_token,
        )
        return df_results

    def run_xai_and_export_only(self) -> None:
        """Run ONNX export and XAI visualization from saved *_best.pt checkpoints."""
        splitter = RUGDSceneSplitter(search_dirs=self.config.data.search_dirs)
        _, _, va_imgs, va_masks = splitter.resolve_splits(
            max_samples=self.config.data.max_samples,
            val_ratio=self.config.data.val_ratio,
        )
        val_ds = RUGDDataset(va_imgs, va_masks, image_size=self.config.data.image_size, is_train=False)
        dummy_shape = (1, 3, self.config.data.image_size[0], self.config.data.image_size[1])

        from .training.callbacks import CheckpointManager

        for model_name in self.config.target_models:
            model = ModelRegistry.create(
                model_name,
                num_classes=self.config.data.num_classes,
                hf_token=self.config.hf_token,
            )
            ckpt_path = os.path.join(self.config.output.save_dir, f"{model_name}_best.pt")
            CheckpointManager.load(model, ckpt_path, "cpu")
            ONNXExporter.export(
                model,
                os.path.join(self.config.output.save_dir, f"{model_name}.onnx"),
                input_shape=dummy_shape,
            )
            del model

        XAIRunner().generate_comparative_figures(
            val_dataset=val_ds,
            model_names=self.config.target_models,
            num_classes=self.config.data.num_classes,
            save_dir=self.config.output.save_dir,
            fig_dir=self.config.output.fig_dir,
            device=self.device,
            num_samples=self.config.output.xai_num_samples,
            hf_token=self.config.hf_token,
        )
