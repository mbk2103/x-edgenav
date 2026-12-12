"""Strategy-pattern XAI explainers (Grad-CAM & Self-Attention) and multi-model runner."""

from abc import ABC, abstractmethod
import gc
import os
from typing import Dict, List, Sequence, Tuple
import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from ..data.palette import CLASS_NAMES
from ..data.transforms import AugmentationBuilder
from ..models.base import BaseSegmentationModel
from ..models.registry import ModelRegistry
from ..training.callbacks import CheckpointManager


class BaseExplainer(ABC):
    """Strategy interface for generating spatial attribution heatmaps."""

    @abstractmethod
    def explain(
        self,
        model: BaseSegmentationModel,
        input_tensor: torch.Tensor,
        target_class_idx: int,
        target_size: Tuple[int, int],
    ) -> np.ndarray:
        """Return normalized [0, 1] heatmap resized to (width, height) = target_size."""


class GradCAMExplainer(BaseExplainer):
    """Gradient-weighted Class Activation Mapping for CNN and hybrid decoders/ASPP heads."""

    def explain(
        self,
        model: BaseSegmentationModel,
        input_tensor: torch.Tensor,
        target_class_idx: int,
        target_size: Tuple[int, int],
    ) -> np.ndarray:
        target_layer = model.xai_target_layer()
        if target_layer is None:
            raise ValueError(f"{type(model).__name__} does not define xai_target_layer() for Grad-CAM.")

        model.eval()
        activations = None
        gradients = None

        def fwd_hook(_module, _inp, out):
            nonlocal activations
            activations = out

        def bwd_hook(_module, _grad_in, grad_out):
            nonlocal gradients
            gradients = grad_out[0]

        h_fwd = target_layer.register_forward_hook(fwd_hook)
        h_bwd = target_layer.register_full_backward_hook(bwd_hook)
        try:
            model.zero_grad()
            output = model(input_tensor)
            output[0, target_class_idx].sum().backward()
        finally:
            h_fwd.remove()
            h_bwd.remove()

        weights = torch.mean(gradients, dim=[2, 3], keepdim=True)
        cam = torch.sum(weights * activations, dim=1).squeeze().detach().cpu()
        cam = F.relu(cam).numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cv2.resize(cam, target_size, interpolation=cv2.INTER_CUBIC)


class AttentionExplainer(BaseExplainer):
    """Extracts last-block multi-head self-attention spatial map for SegFormer models."""

    def explain(
        self,
        model: BaseSegmentationModel,
        input_tensor: torch.Tensor,
        target_class_idx: int,
        target_size: Tuple[int, int],
    ) -> np.ndarray:
        model.eval()
        model.model.config._attn_implementation = "eager"
        with torch.no_grad():
            outputs = model.model(pixel_values=input_tensor, output_attentions=True)
            last_attn = outputs.attentions[-1][0]
            spatial_attn = last_attn.mean(dim=0).mean(dim=-1)
            side = int(np.sqrt(spatial_attn.shape[0]))
            attn_grid = spatial_attn[: side * side].reshape(side, side).cpu().numpy()
            attn_grid = (attn_grid - attn_grid.min()) / (attn_grid.max() - attn_grid.min() + 1e-8)
            return cv2.resize(attn_grid, target_size, interpolation=cv2.INTER_CUBIC)


class XAIRunner:
    """Runs comparative XAI visualization across registered models and validation samples."""

    def __init__(self):
        self._strategies: Dict[str, BaseExplainer] = {
            "cnn": GradCAMExplainer(),
            "hybrid": GradCAMExplainer(),
            "vit": AttentionExplainer(),
        }

    def register_strategy(self, paradigm: str, explainer: BaseExplainer) -> None:
        """Allow registering custom XAI strategies without modifying XAIRunner (OCP)."""
        self._strategies[paradigm] = explainer

    @staticmethod
    def _overlay_heatmap(raw_img: np.ndarray, heat: np.ndarray) -> np.ndarray:
        color = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * heat), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        return cv2.addWeighted(raw_img, 0.55, color, 0.45, 0)

    def generate_comparative_figures(
        self,
        val_dataset,
        model_names: Sequence[str],
        num_classes: int,
        save_dir: str,
        fig_dir: str,
        device: str,
        num_samples: int = 5,
        hf_token: str = None,
    ) -> None:
        """Generate per-sample and multi-sample XAI grids from saved best checkpoints."""
        os.makedirs(fig_dir, exist_ok=True)
        n_avail = len(val_dataset)
        if n_avail == 0 or not model_names:
            return

        sample_indices = np.linspace(0, n_avail - 1, min(num_samples, n_avail), dtype=int)
        mean = np.array(AugmentationBuilder.IMAGENET_MEAN)
        std = np.array(AugmentationBuilder.IMAGENET_STD)

        samples = []
        for idx in sample_indices:
            img_t, mask_t = val_dataset[int(idx)]
            raw_img = np.clip((img_t.permute(1, 2, 0).numpy() * std + mean) * 255.0, 0, 255).astype(np.uint8)
            candidates = [int(c) for c in torch.unique(mask_t) if int(c) in (1, 2, 3, 10, 11)]
            target_cls = candidates[0] if candidates else 1
            samples.append((img_t, raw_img, target_cls))

        overlays: Dict[str, List[np.ndarray]] = {m: [] for m in model_names}
        for m_name in model_names:
            model = ModelRegistry.create(m_name, num_classes=num_classes, hf_token=hf_token).to(device)
            CheckpointManager.load(model, os.path.join(save_dir, f"{m_name}_best.pt"), device)
            explainer = self._strategies.get(model.paradigm)
            if explainer is None:
                raise ValueError(f"No XAI explainer registered for paradigm '{model.paradigm}'.")

            for img_t, raw_img, target_cls in samples:
                inp = img_t.unsqueeze(0).to(device)
                heat = explainer.explain(model, inp, target_cls, (raw_img.shape[1], raw_img.shape[0]))
                overlays[m_name].append(self._overlay_heatmap(raw_img, heat))

            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        n_cols = 1 + len(model_names)
        fig_all, axes_all = plt.subplots(len(samples), n_cols, figsize=(4.4 * n_cols, 4.0 * len(samples)), dpi=200)
        if len(samples) == 1:
            axes_all = np.expand_dims(axes_all, axis=0)

        for r_idx, (_, raw_img, target_cls) in enumerate(samples):
            cls_name = CLASS_NAMES[target_cls]
            imgs_row = [raw_img] + [overlays[m][r_idx] for m in model_names]
            titles_row = [f"(a) Original #{r_idx + 1}"] + [
                f"{m.split('_')[0]} ({cls_name})" for m in model_names
            ]

            fig_s, ax_s = plt.subplots(1, n_cols, figsize=(4.4 * n_cols, 4.4), dpi=250)
            for c_idx, (im_show, ttl) in enumerate(zip(imgs_row, titles_row)):
                ax_s[c_idx].imshow(im_show)
                ax_s[c_idx].set_title(ttl, fontweight="bold", fontsize=9.5)
                ax_s[c_idx].axis("off")

                axes_all[r_idx, c_idx].imshow(im_show)
                axes_all[r_idx, c_idx].set_title(ttl, fontweight="bold", fontsize=9.0)
                axes_all[r_idx, c_idx].axis("off")

            fig_s.tight_layout()
            fig_s.savefig(os.path.join(fig_dir, f"fig4_xai_sample_{r_idx + 1}.png"), dpi=300, bbox_inches="tight")
            fig_s.savefig(os.path.join(fig_dir, f"fig4_xai_sample_{r_idx + 1}.pdf"), bbox_inches="tight")
            plt.close(fig_s)

        fig_all.tight_layout()
        fig_all.savefig(os.path.join(fig_dir, "fig4_xai_comparison_5samples.png"), dpi=300, bbox_inches="tight")
        fig_all.savefig(os.path.join(fig_dir, "fig4_xai_comparison_5samples.pdf"), bbox_inches="tight")
        plt.close(fig_all)
