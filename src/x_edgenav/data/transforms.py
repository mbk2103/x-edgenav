"""Albumentations augmentation pipeline builder for terrain semantic segmentation."""

from typing import Tuple
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2


class AugmentationBuilder:
    """Builds training and validation Albumentations transform pipelines."""

    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)

    @classmethod
    def build(cls, image_size: Tuple[int, int], is_train: bool = True) -> A.Compose:
        """Return an Albumentations Compose object for training or validation."""
        h, w = image_size
        if not is_train:
            return A.Compose([
                A.Resize(h, w),
                A.Normalize(mean=cls.IMAGENET_MEAN, std=cls.IMAGENET_STD),
                ToTensorV2(),
            ])

        return A.Compose([
            A.Resize(h, w),
            A.HorizontalFlip(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.06,
                scale_limit=0.12,
                rotate_limit=12,
                p=0.5,
                border_mode=cv2.BORDER_CONSTANT,
            ),
            A.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, p=0.4),
            A.CoarseDropout(
                max_holes=4,
                max_height=32,
                max_width=32,
                min_holes=1,
                min_height=16,
                min_width=16,
                mask_fill_value=0,
                p=0.20,
            ),
            A.Normalize(mean=cls.IMAGENET_MEAN, std=cls.IMAGENET_STD),
            ToTensorV2(),
        ])
