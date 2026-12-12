"""PyTorch Dataset implementation for RUGD images and RGB segmentation masks."""

from typing import Callable, List, Optional, Tuple
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from .palette import FastColorMapper, RUGD_PALETTE
from .transforms import AugmentationBuilder


class RUGDDataset(Dataset):
    """Loads paired RGB images and color-coded segmentation masks."""

    def __init__(
        self,
        image_paths: List[str],
        mask_paths: List[str],
        image_size: Tuple[int, int] = (512, 512),
        is_train: bool = True,
        mapper: Optional[FastColorMapper] = None,
        transform: Optional[Callable] = None,
    ):
        if len(image_paths) != len(mask_paths):
            raise ValueError("image_paths and mask_paths must have identical lengths.")
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.mapper = mapper or FastColorMapper(RUGD_PALETTE)
        self.transforms = transform or AugmentationBuilder.build(image_size, is_train=is_train)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        image = np.array(Image.open(self.image_paths[idx]).convert("RGB"))
        mask_rgb = np.array(Image.open(self.mask_paths[idx]).convert("RGB"))
        mask = self.mapper.map_to_index(mask_rgb)

        augmented = self.transforms(image=image, mask=mask)
        return augmented["image"], augmented["mask"].long()
