"""Scene-balanced, leakage-free dataset discovery and train/val splitting for RUGD."""

from collections import defaultdict
import glob
import os
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from PIL import Image

from .palette import RUGD_PALETTE


class RUGDSceneSplitter:
    """Pairs RUGD frames and annotations by (scene, filename) and splits each scene temporally."""

    def __init__(
        self,
        search_dirs: Sequence[str] = (
            "/kaggle/input",
            "./RUGD",
            "./data/RUGD",
            "/content/RUGD",
            "./rugd_dataset",
        ),
    ):
        self.search_dirs = tuple(search_dirs)

    def resolve_splits(
        self,
        max_samples: Optional[int] = None,
        val_ratio: float = 0.20,
    ) -> Tuple[List[str], List[str], List[str], List[str]]:
        """Return (train_images, train_masks, val_images, val_masks) across all scenes."""
        scene_pairs = self._discover_scene_pairs()
        if not scene_pairs:
            print(
                "[DATA] RUGD not found under configured paths. "
                "Generating synthetic fallback data for pipeline testing."
            )
            imgs, masks = self.create_fallback_data()
            split_idx = int(len(imgs) * (1.0 - val_ratio))
            return imgs[:split_idx], masks[:split_idx], imgs[split_idx:], masks[split_idx:]

        return self._split_scene_pairs(scene_pairs, max_samples=max_samples, val_ratio=val_ratio)

    def _discover_scene_pairs(self) -> Dict[str, List[Tuple[str, str]]]:
        """Scan search directories, deduplicate nested glob hits, and pair by (scene, filename)."""
        scene_pairs: Dict[str, List[Tuple[str, str]]] = defaultdict(list)

        for base_dir in self.search_dirs:
            if not os.path.exists(base_dir):
                continue

            img_candidates = sorted(
                set(glob.glob(f"{base_dir}/**/RUGD_frames-with-annotations/**/*.png", recursive=True))
            )
            mask_candidates = sorted(
                set(glob.glob(f"{base_dir}/**/RUGD_annotations/**/*.png", recursive=True))
            )
            if not (img_candidates and mask_candidates):
                continue

            mask_map = {
                (os.path.basename(os.path.dirname(p)), os.path.basename(p)): p
                for p in mask_candidates
            }
            for img_p in img_candidates:
                scene = os.path.basename(os.path.dirname(img_p))
                fname = os.path.basename(img_p)
                key = (scene, fname)
                if key in mask_map:
                    scene_pairs[scene].append((img_p, mask_map[key]))

            total = sum(len(v) for v in scene_pairs.values())
            print(f"[DATA] RUGD detected at {base_dir}: {len(scene_pairs)} scenes, {total} paired frames.")
            break

        return scene_pairs

    @staticmethod
    def _split_scene_pairs(
        scene_pairs: Dict[str, List[Tuple[str, str]]],
        max_samples: Optional[int],
        val_ratio: float,
    ) -> Tuple[List[str], List[str], List[str], List[str]]:
        """Apply proportional sampling and per-scene temporal block splitting (first 80% / last 20%)."""
        train_imgs, train_masks, val_imgs, val_masks = [], [], [], []
        total_paired = sum(len(v) for v in scene_pairs.values())

        for scene in sorted(scene_pairs.keys()):
            pairs = sorted(scene_pairs[scene], key=lambda x: os.path.basename(x[0]))
            if max_samples is not None and max_samples < total_paired:
                keep_n = min(len(pairs), max(5, int(round(len(pairs) * (max_samples / total_paired)))))
                idxs = np.linspace(0, len(pairs) - 1, keep_n, dtype=int)
                pairs = [pairs[i] for i in idxs]

            split_idx = max(1, int(len(pairs) * (1.0 - val_ratio)))
            if split_idx >= len(pairs) and len(pairs) > 1:
                split_idx = len(pairs) - 1

            for img_p, msk_p in pairs[:split_idx]:
                train_imgs.append(img_p)
                train_masks.append(msk_p)
            for img_p, msk_p in pairs[split_idx:]:
                val_imgs.append(img_p)
                val_masks.append(msk_p)

        print(
            f"[DATA] Scene-balanced split -> Train: {len(train_imgs)} | "
            f"Val: {len(val_imgs)} (Total: {len(train_imgs) + len(val_imgs)})"
        )
        return train_imgs, train_masks, val_imgs, val_masks

    @staticmethod
    def create_fallback_data(root: str = "./mock_rugd", count: int = 64) -> Tuple[List[str], List[str]]:
        """Generate synthetic RGB image/mask pairs when RUGD is unavailable."""
        os.makedirs(f"{root}/frames", exist_ok=True)
        os.makedirs(f"{root}/masks", exist_ok=True)
        img_list, mask_list = [], []
        palette_keys = list(RUGD_PALETTE.keys())

        for i in range(count):
            arr_img = np.random.randint(0, 256, (384, 384, 3), dtype=np.uint8)
            idx_mask = np.random.randint(0, len(palette_keys), (384, 384))
            arr_mask = np.array([palette_keys[p] for p in idx_mask.flatten()], dtype=np.uint8).reshape(384, 384, 3)

            p_img = f"{root}/frames/f_{i}.png"
            p_mask = f"{root}/masks/m_{i}.png"
            Image.fromarray(arr_img).save(p_img)
            Image.fromarray(arr_mask).save(p_mask)
            img_list.append(p_img)
            mask_list.append(p_mask)
        return img_list, mask_list
