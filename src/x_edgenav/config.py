"""Configuration dataclasses and JSON serialization for X-EdgeNav."""

from dataclasses import asdict, dataclass, field
import json
import os
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class DataConfig:
    """Dataset, preprocessing, and split configuration."""

    num_classes: int = 25
    ignore_index: int = 0
    image_size: Tuple[int, int] = (512, 512)
    max_samples: Optional[int] = None
    val_ratio: float = 0.20
    search_dirs: Tuple[str, ...] = (
        "/kaggle/input",
        "./RUGD",
        "./data/RUGD",
        "/content/RUGD",
        "./rugd_dataset",
    )


@dataclass
class TrainingConfig:
    """Optimization, hardware, and regularization configuration."""

    seed: int = 42
    batch_size: int = 8
    gradient_accumulation_steps: int = 2
    num_workers: int = 4
    device: str = "auto"
    epochs: int = 25
    warmup_epochs: int = 2
    learning_rate: float = 3e-4
    min_learning_rate: float = 1e-6
    weight_decay: float = 1e-2
    label_smoothing: float = 0.05
    early_stopping_patience: int = 6
    log_interval_batches: int = 100
    model_lrs: Dict[str, float] = field(
        default_factory=lambda: {
            "DeepLabV3Plus_MobileNetV2": 3e-4,
            "FPN_EfficientNetB0": 3e-4,
            "DeepLabV3_MobileViT_Small": 2e-4,
            "SegFormer_B0": 1.5e-4,
        }
    )

    def resolve_device(self) -> str:
        """Resolve 'auto' to 'cuda' if available, else 'cpu'."""
        if self.device != "auto":
            return self.device
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"


@dataclass
class OutputConfig:
    """Output directories and visualization settings."""

    save_dir: str = "./outputs_x_edgenav"
    fig_dir: str = "./outputs_x_edgenav/figures"
    xai_num_samples: int = 5


@dataclass
class ExperimentConfig:
    """Top-level experiment configuration combining data, training, and output settings."""

    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    target_models: List[str] = field(
        default_factory=lambda: [
            "DeepLabV3Plus_MobileNetV2",
            "FPN_EfficientNetB0",
            "DeepLabV3_MobileViT_Small",
            "SegFormer_B0",
        ]
    )
    hf_token: Optional[str] = field(
        default_factory=lambda: os.environ.get("HF_TOKEN") or None
    )

    @classmethod
    def from_json(cls, json_path: str) -> "ExperimentConfig":
        """Load configuration from a JSON file."""
        with open(json_path, "r", encoding="utf-8") as f:
            raw: Dict[str, Any] = json.load(f)

        data_raw = dict(raw.get("data", {}))
        if "image_size" in data_raw:
            data_raw["image_size"] = tuple(data_raw["image_size"])
        if "search_dirs" in data_raw:
            data_raw["search_dirs"] = tuple(data_raw["search_dirs"])

        return cls(
            data=DataConfig(**data_raw),
            training=TrainingConfig(**raw.get("training", {})),
            output=OutputConfig(**raw.get("output", {})),
            target_models=list(
                raw.get(
                    "target_models",
                    [
                        "DeepLabV3Plus_MobileNetV2",
                        "FPN_EfficientNetB0",
                        "DeepLabV3_MobileViT_Small",
                        "SegFormer_B0",
                    ],
                )
            ),
            hf_token=os.environ.get("HF_TOKEN") or None,
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration to a plain dictionary without secrets."""
        payload = asdict(self)
        payload.pop("hf_token", None)
        return payload
