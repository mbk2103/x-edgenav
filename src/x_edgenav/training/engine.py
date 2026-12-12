"""DIP-compliant training engine with FP16 AMP, gradient accumulation, warmup, and cosine LR."""

import os
import time
from typing import Dict, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..config import TrainingConfig
from ..evaluation.metrics import BaseEvaluator, SemanticConfusionEvaluator
from ..losses.segmentation import BaseSegmentationLoss, ComboSegmentationLoss
from ..models.base import BaseSegmentationModel
from .callbacks import CheckpointManager, EarlyStopping


class TrainingEngine:
    """Trains and evaluates any `BaseSegmentationModel` using injected loss and evaluator abstractions."""

    def __init__(
        self,
        model_name: str,
        model: BaseSegmentationModel,
        train_cfg: TrainingConfig,
        num_classes: int,
        ignore_index: int,
        save_dir: str,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: Optional[BaseSegmentationLoss] = None,
        evaluator: Optional[BaseEvaluator] = None,
    ):
        self.model_name = model_name
        self.device = train_cfg.resolve_device()
        self.model = model.to(self.device)
        self.cfg = train_cfg
        self.save_dir = save_dir
        self.train_loader = train_loader
        self.val_loader = val_loader

        self.criterion = criterion or ComboSegmentationLoss(
            num_classes=num_classes,
            ignore_index=ignore_index,
            label_smoothing=train_cfg.label_smoothing,
        )
        self.evaluator = evaluator or SemanticConfusionEvaluator(
            num_classes=num_classes,
            ignore_index=ignore_index,
        )

        base_lr = train_cfg.model_lrs.get(model_name, train_cfg.learning_rate)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=base_lr,
            weight_decay=train_cfg.weight_decay,
        )
        warmup = torch.optim.lr_scheduler.LinearLR(
            self.optimizer, start_factor=0.2, total_iters=train_cfg.warmup_epochs
        )
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=max(1, train_cfg.epochs - train_cfg.warmup_epochs),
            eta_min=train_cfg.min_learning_rate,
        )
        self.scheduler = torch.optim.lr_scheduler.SequentialLR(
            self.optimizer, schedulers=[warmup, cosine], milestones=[train_cfg.warmup_epochs]
        )

        use_amp = self.device == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        self.early_stopping = EarlyStopping(patience=train_cfg.early_stopping_patience)
        self.history: Dict[str, list] = {
            "epoch": [],
            "train_loss": [],
            "val_loss": [],
            "val_miou": [],
            "val_pacc": [],
        }

    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        running_loss = 0.0
        total_batches = len(self.train_loader)
        epoch_start = time.time()
        self.optimizer.zero_grad()

        current_lr = self.optimizer.param_groups[0]["lr"]
        print(f"\n>>> [{self.model_name}] Epoch {epoch:02d}/{self.cfg.epochs:02d} | LR: {current_lr:.6f}")

        for batch_idx, (images, masks) in enumerate(self.train_loader, 1):
            images = images.to(self.device, non_blocking=True)
            masks = masks.to(self.device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=(self.device == "cuda")):
                outputs = self.model(images)
                loss = self.criterion(outputs, masks) / self.cfg.gradient_accumulation_steps

            self.scaler.scale(loss).backward()

            if batch_idx % self.cfg.gradient_accumulation_steps == 0 or batch_idx == total_batches:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()

            running_loss += loss.item() * self.cfg.gradient_accumulation_steps

            if batch_idx % self.cfg.log_interval_batches == 0 or batch_idx == total_batches:
                avg_loss = running_loss / batch_idx
                elapsed = time.time() - epoch_start
                print(
                    f"  [Train] Epoch {epoch:02d} | {batch_idx:03d}/{total_batches:03d} | "
                    f"Loss: {avg_loss:.4f} | {elapsed:.1f}s"
                )

        return running_loss / max(total_batches, 1)

    @torch.no_grad()
    def validate(self, epoch: int) -> Tuple[float, float, float, np.ndarray]:
        self.model.eval()
        running_loss = 0.0
        self.evaluator.reset()
        total_batches = len(self.val_loader)

        for images, masks in self.val_loader:
            images = images.to(self.device, non_blocking=True)
            masks = masks.to(self.device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=(self.device == "cuda")):
                outputs = self.model(images)
                loss = self.criterion(outputs, masks)

            running_loss += loss.item()
            self.evaluator.update(outputs, masks)

        val_loss = running_loss / max(total_batches, 1)
        val_miou, val_pacc, per_class_iou = self.evaluator.compute()
        print(
            f"  [Val]   Epoch {epoch:02d} -> Loss: {val_loss:.4f} | "
            f"mIoU: {val_miou:.2f}% | Pixel Acc: {val_pacc:.2f}%"
        )
        return val_loss, val_miou, val_pacc, per_class_iou

    def run(self) -> Tuple[float, float, np.ndarray, Dict[str, list]]:
        best_miou = 0.0
        best_pacc = 0.0
        best_per_class = np.zeros(self.evaluator.num_classes, dtype=np.float64)
        ckpt_path = os.path.join(self.save_dir, f"{self.model_name}_best.pt")
        start_time = time.time()

        for ep in range(1, self.cfg.epochs + 1):
            tr_loss = self.train_epoch(ep)
            vl_loss, miou, pacc, per_class_iou = self.validate(ep)
            self.scheduler.step()

            self.history["epoch"].append(ep)
            self.history["train_loss"].append(tr_loss)
            self.history["val_loss"].append(vl_loss)
            self.history["val_miou"].append(miou)
            self.history["val_pacc"].append(pacc)

            if self.early_stopping.step(miou):
                best_miou = miou
                best_pacc = pacc
                best_per_class = per_class_iou
                CheckpointManager.save_clean(self.model, ckpt_path)
                print(f"  [BEST] Updated mIoU: {best_miou:.2f}% -> saved {ckpt_path}")

            if self.early_stopping.early_stop:
                print(f"\n[EARLY-STOP] No improvement for {self.cfg.early_stopping_patience} epochs.")
                break

        CheckpointManager.load(self.model, ckpt_path, self.device)
        elapsed_min = (time.time() - start_time) / 60.0
        print(f"\n[DONE] {self.model_name} finished in {elapsed_min:.2f} min | Best mIoU: {best_miou:.2f}%")
        return best_miou, best_pacc, best_per_class, self.history
