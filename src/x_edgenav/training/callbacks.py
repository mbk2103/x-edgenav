"""Training callbacks for early stopping and sanitized checkpoint saving."""

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch.nn as nn


class EarlyStopping:
    """Monitors validation score and signals stop after `patience` epochs without improvement."""

    def __init__(self, patience: int = 6, min_delta: float = 0.05):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def step(self, current_score: float) -> bool:
        """Update state with `current_score`; return True when a new best is achieved."""
        if self.best_score is None or current_score > self.best_score + self.min_delta:
            self.best_score = current_score
            self.counter = 0
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.early_stop = True
        return False


class CheckpointManager:
    """Saves and restores PyTorch state_dicts without profiling artifacts."""

    @staticmethod
    def save_clean(model: "nn.Module", path: str) -> None:
        import torch

        os.makedirs(os.path.dirname(path), exist_ok=True)
        clean_state = {
            k: v
            for k, v in model.state_dict().items()
            if not k.endswith("total_ops") and not k.endswith("total_params")
        }
        torch.save(clean_state, path)

    @staticmethod
    def load(model: "nn.Module", path: str, device: str) -> None:
        import torch

        if os.path.exists(path):
            state = torch.load(path, map_location=device)
            model.load_state_dict(state, strict=False)
