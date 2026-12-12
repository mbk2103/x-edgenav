"""Publication-ready matplotlib plots (learning dynamics, overlap-free Pareto, per-class IoU) and LaTeX table generator."""

import os
from typing import Dict, List
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..data.palette import CLASS_NAMES


class PublicationVisualizer:
    """Generates 300 DPI PNG + vector PDF figures and IEEE LaTeX benchmark tables."""

    MODEL_STYLES: Dict[str, tuple] = {
        "DeepLabV3Plus_MobileNetV2": ("DeepLabV3+ (MNv2)", "#1f77b4"),
        "FPN_EfficientNetB0": ("FPN (EffNet-B0)", "#2ca02c"),
        "DeepLabV3_MobileViT_Small": ("MobileViT-S (Hybrid)", "#9467bd"),
        "SegFormer_B0": ("SegFormer-B0 (ViT)", "#e67e22"),
    }

    @classmethod
    def plot_all(
        cls,
        df_summary: pd.DataFrame,
        histories: Dict[str, Dict[str, list]],
        class_ious: Dict[str, np.ndarray],
        fig_dir: str,
    ) -> None:
        os.makedirs(fig_dir, exist_ok=True)
        plt.rcParams.update({
            "font.size": 10.5,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
        })
        cls._plot_learning_dynamics(histories, fig_dir)
        cls._plot_pareto(df_summary, fig_dir)
        cls._plot_per_class_iou(class_ious, fig_dir)

    @classmethod
    def _plot_learning_dynamics(cls, histories: Dict[str, Dict[str, list]], fig_dir: str) -> None:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=300)
        for m_name, hist in histories.items():
            short, color = cls.MODEL_STYLES.get(m_name, (m_name, "#333333"))
            ax1.plot(hist["epoch"], hist["train_loss"], linestyle="--", color=color, alpha=0.55, label=f"{short} (Train)")
            ax1.plot(hist["epoch"], hist["val_loss"], linestyle="-", marker="s", markersize=4, color=color, linewidth=2, label=f"{short} (Val)")
            ax2.plot(hist["epoch"], hist["val_miou"], linestyle="-", marker="D", markersize=4, color=color, linewidth=2.2, label=short)

        ax1.set_title("(a) Hybrid Loss Convergence", fontweight="bold")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.grid(True, linestyle=":", alpha=0.6)
        ax1.legend(fontsize=8.5, ncol=2, frameon=True)

        ax2.set_title("(b) Validation mIoU (%) Progression", fontweight="bold")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("mIoU (%)")
        ax2.grid(True, linestyle=":", alpha=0.6)
        ax2.legend(fontsize=9, frameon=True)

        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "fig1_learning_dynamics.png"), dpi=300, bbox_inches="tight")
        fig.savefig(os.path.join(fig_dir, "fig1_learning_dynamics.pdf"), bbox_inches="tight")
        plt.close(fig)

    @classmethod
    def _plot_pareto(cls, df_summary: pd.DataFrame, fig_dir: str) -> None:
        fig, ax = plt.subplots(figsize=(8.2, 5.2), dpi=300)
        ax.axvspan(0.0, 33.3, color="#ECFDF5", alpha=0.55, zorder=0)
        ax.axvline(x=33.3, color="#C0392B", linestyle="--", linewidth=1.5, zorder=2, label="Real-Time Limit (30 FPS / 33.3 ms)")

        offsets = [(16, 10), (16, -24), (-115, 12), (16, 14)]
        for idx, row in df_summary.iterrows():
            m_name = row["Model"]
            short, color = cls.MODEL_STYLES.get(m_name, (m_name, "#333333"))
            lat = float(row["Latency (ms)"])
            miou = float(row["mIoU (%)"])
            flops = max(1.0, float(row["FLOPs (G)"]))
            fps = float(row["FPS"])

            ax.scatter(lat, miou, s=flops * 48, c=color, alpha=0.9, edgecolors="#0F172A", linewidth=1.4, zorder=4, label=short)
            dx, dy = offsets[idx % len(offsets)]
            ax.annotate(
                f"{short}\nmIoU: {miou:.2f}% | {fps:.1f} FPS\n{lat:.2f} ms | {flops:.2f}G",
                xy=(lat, miou),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=color, alpha=0.94),
                arrowprops=dict(arrowstyle="->", color=color, lw=1.1),
                zorder=5,
            )

        ax.set_title("Pareto Efficiency: Inference Latency vs. mIoU", fontweight="bold")
        ax.set_xlabel("Latency (ms) ↓")
        ax.set_ylabel("Validation mIoU (%) ↑")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=8.5, markerscale=0.5, frameon=True)

        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "fig2_pareto_frontier.png"), dpi=300, bbox_inches="tight")
        fig.savefig(os.path.join(fig_dir, "fig2_pareto_frontier.pdf"), bbox_inches="tight")
        plt.close(fig)

    @classmethod
    def _plot_per_class_iou(cls, class_ious: Dict[str, np.ndarray], fig_dir: str) -> None:
        fig, ax = plt.subplots(figsize=(16, 5.6), dpi=300)
        valid_indices = list(range(1, len(CLASS_NAMES)))
        labels = [CLASS_NAMES[i] for i in valid_indices]
        x = np.arange(len(labels))
        model_names = list(class_ious.keys())
        n_models = len(model_names)
        width = 0.82 / max(1, n_models)

        for m_idx, m_name in enumerate(model_names):
            short, color = cls.MODEL_STYLES.get(m_name, (m_name, "#333333"))
            scores = [class_ious[m_name][i] for i in valid_indices]
            pos = x + (m_idx - (n_models - 1) / 2.0) * width
            ax.bar(pos, scores, width, label=short, color=color, edgecolor="black", linewidth=0.4)

        ax.set_title("Per-Class IoU (%) Comparison Across Official RUGD Classes", fontweight="bold")
        ax.set_ylabel("IoU (%)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=38, ha="right", fontsize=9)
        ax.set_ylim(0, 100)
        ax.grid(True, axis="y", linestyle=":", alpha=0.6)
        ax.legend(ncol=max(1, n_models), frameon=True, loc="upper right")

        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "fig3_per_class_iou.png"), dpi=300, bbox_inches="tight")
        fig.savefig(os.path.join(fig_dir, "fig3_per_class_iou.pdf"), bbox_inches="tight")
        plt.close(fig)

    @staticmethod
    def save_latex_table(records: List[Dict], save_dir: str) -> str:
        """Write IEEE conference benchmark table to siu_latex_table.tex."""
        os.makedirs(save_dir, exist_ok=True)
        arch_map = {
            "DeepLabV3Plus_MobileNetV2": ("DeepLabV3+", "MobileNetV2 (CNN)"),
            "FPN_EfficientNetB0": ("FPN", "EfficientNet-B0 (CNN)"),
            "DeepLabV3_MobileViT_Small": ("DeepLabV3", "MobileViT-S (Hybrid)"),
            "SegFormer_B0": ("SegFormer", "MiT-B0 (ViT)"),
        }
        lines = [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\caption{Lightweight Semantic Segmentation Benchmark on RUGD}",
            r"\label{tab:rugd_benchmark}",
            r"\resizebox{\columnwidth}{!}{%",
            r"\begin{tabular}{lccccccc}",
            r"\hline",
            r"\textbf{Arch.} & \textbf{Backbone} & \textbf{Params (M)} & \textbf{FLOPs (G)} & \textbf{Latency (ms)} & \textbf{FPS} & \textbf{PA (\%)} & \textbf{mIoU (\%)} \\",
            r"\hline",
        ]
        for r in records:
            arch, bb = arch_map.get(r["Model"], (r["Model"], "-"))
            lines.append(
                f"{arch} & {bb} & {r['Params (M)']} & {r['FLOPs (G)']} & "
                f"{r['Latency (ms)']} & {r['FPS']} & {r['Pixel Acc (%)']} & {r['mIoU (%)']} \\\\"
            )
        lines.extend([r"\hline", r"\end{tabular}%", r"}", r"\end{table}"])

        out_path = os.path.join(save_dir, "siu_latex_table.tex")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        return out_path
