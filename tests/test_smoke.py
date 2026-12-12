"""Unit and smoke tests for X-EdgeNav core modules (plus optional PyTorch checks)."""

import json
import os
import tempfile
import unittest
import numpy as np
from PIL import Image

from x_edgenav.config import ExperimentConfig
from x_edgenav.data.palette import CLASS_NAMES, FastColorMapper, RUGD_PALETTE
from x_edgenav.data.splitter import RUGDSceneSplitter
from x_edgenav.evaluation.metrics import SemanticConfusionEvaluator
from x_edgenav.models.registry import ModelRegistry
from x_edgenav.training.callbacks import EarlyStopping

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class TestCorePipeline(unittest.TestCase):
    def test_palette_and_lut_mapping(self):
        self.assertEqual(len(RUGD_PALETTE), 25)
        self.assertEqual(len(CLASS_NAMES), 25)
        mapper = FastColorMapper(RUGD_PALETTE)
        rgb = np.zeros((4, 4, 3), dtype=np.uint8)
        rgb[0, 0] = (108, 64, 20)     # Dirt -> 1
        rgb[1, 1] = (0, 128, 255)     # Water -> 6
        rgb[2, 2] = (0, 0, 255)       # Sky -> 7
        rgb[3, 3] = (123, 45, 67)     # Unknown -> 0
        idx = mapper.map_to_index(rgb)
        self.assertEqual(int(idx[0, 0]), 1)
        self.assertEqual(int(idx[1, 1]), 6)
        self.assertEqual(int(idx[2, 2]), 7)
        self.assertEqual(int(idx[3, 3]), 0)

    def test_scene_splitter_dedup_and_pairing(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Nested folder mimics Kaggle's repeated RUGD_frames-with-annotations/RUGD_frames-with-annotations
            frames_dir = os.path.join(tmp, "RUGD", "RUGD_frames-with-annotations", "RUGD_frames-with-annotations")
            anns_dir = os.path.join(tmp, "RUGD", "RUGD_annotations", "RUGD_annotations")
            for scene, n_frames, n_anns in [("creek", 10, 10), ("park-8", 10, 12)]:
                os.makedirs(os.path.join(frames_dir, scene), exist_ok=True)
                os.makedirs(os.path.join(anns_dir, scene), exist_ok=True)
                for i in range(n_frames):
                    Image.new("RGB", (8, 8)).save(os.path.join(frames_dir, scene, f"{scene}_{i:05d}.png"))
                for i in range(n_anns):
                    Image.new("RGB", (8, 8)).save(os.path.join(anns_dir, scene, f"{scene}_{i:05d}.png"))

            splitter = RUGDSceneSplitter(search_dirs=(tmp,))
            tr_i, tr_m, va_i, va_m = splitter.resolve_splits(max_samples=None, val_ratio=0.2)
            # 10 + 10 paired unique frames (extra 2 annotations in park-8 must be ignored, no double glob)
            self.assertEqual(len(tr_i) + len(va_i), 20)
            self.assertEqual(len(tr_i), 16)
            self.assertEqual(len(va_i), 4)
            # Every frame/mask pair shares exact basename and scene
            for ip, mp in zip(tr_i + va_i, tr_m + va_m):
                self.assertEqual(os.path.basename(ip), os.path.basename(mp))
                self.assertEqual(os.path.basename(os.path.dirname(ip)), os.path.basename(os.path.dirname(mp)))

    def test_confusion_evaluator(self):
        ev = SemanticConfusionEvaluator(num_classes=4, ignore_index=0)
        targets = np.array([[[0, 1], [2, 3]]])
        # Build logits predicting exact argmax [0, 1; 2, 2] -> class 3 missed, class 1 perfect, class 2 partial
        preds = np.zeros((1, 4, 2, 2), dtype=np.float32)
        preds[0, 0, 0, 0] = 5.0
        preds[0, 1, 0, 1] = 5.0
        preds[0, 2, 1, 0] = 5.0
        preds[0, 2, 1, 1] = 5.0
        ev.update(preds, targets)
        miou, pacc, per_cls = ev.compute()
        self.assertAlmostEqual(pacc, 2.0 / 3.0 * 100.0, places=2)
        self.assertAlmostEqual(per_cls[1], 100.0, places=2)
        self.assertAlmostEqual(per_cls[2], 50.0, places=2)
        self.assertAlmostEqual(per_cls[3], 0.0, places=2)
        self.assertAlmostEqual(miou, 50.0, places=2)

    def test_config_json_load_and_no_secret_serialization(self):
        cfg_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "configs", "default_rugd.json")
        )
        cfg = ExperimentConfig.from_json(cfg_path)
        self.assertEqual(cfg.data.num_classes, 25)
        self.assertEqual(cfg.data.image_size, (512, 512))
        self.assertEqual(len(cfg.target_models), 4)
        self.assertNotIn("hf_token", cfg.to_dict())

    def test_early_stopping(self):
        es = EarlyStopping(patience=2, min_delta=0.1)
        self.assertTrue(es.step(30.0))
        self.assertFalse(es.step(30.05))
        self.assertFalse(es.early_stop)
        self.assertFalse(es.step(30.0))
        self.assertTrue(es.early_stop)

    def test_model_registry_custom_registration(self):
        @ModelRegistry.register("_TestDummyArch")
        class _Dummy:
            requires_hf_token = False

            def __init__(self, num_classes: int):
                self.num_classes = num_classes

        inst = ModelRegistry.create("_TestDummyArch", num_classes=25)
        self.assertEqual(inst.num_classes, 25)
        self.assertIn("_TestDummyArch", ModelRegistry.list_models())
        ModelRegistry._registry.pop("_TestDummyArch", None)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed in current environment")
    def test_batch_present_dice_loss(self):
        from x_edgenav.losses.segmentation import ComboSegmentationLoss

        loss_fn = ComboSegmentationLoss(num_classes=5, ignore_index=0)
        logits = torch.randn(2, 5, 16, 16, requires_grad=True)
        targets = torch.ones((2, 16, 16), dtype=torch.long)
        targets[:, :4, :4] = 0
        loss = loss_fn(logits, targets)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))


if __name__ == "__main__":
    unittest.main()
