# X-EdgeNav

**Explainable and Lightweight Semantic Segmentation Benchmark for Autonomous Off-Road Navigation under Edge Constraints**

X-EdgeNav benchmarks four lightweight semantic segmentation paradigms (**Pure CNN**, **Hybrid CNN-ViT**, and **Hierarchical Vision Transformer**) across accuracy (`mIoU`, `Pixel Acc`), edge efficiency (`Params`, `GFLOPs`, `Latency`, `FPS`, `ONNX size`), and visual explainability (**Grad-CAM** & **Self-Attention**) on all **7,436 labeled frames** and **24 official classes** of the **RUGD** dataset.

---

## Benchmark Results (Full RUGD • 7,436 Frames • 24 Classes • Tesla T4, Batch=1)

| Architecture | Paradigm | Params (M) | FLOPs (G) | Latency (ms) | FPS | Pixel Acc (%) | mIoU (%) | ONNX (MB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FPN (EfficientNet-B0)** | Pure CNN (Pyramid) | 5.76 | 8.23 | 15.75 | 63.5 | **91.06** | **41.44** | 20.49 |
| **DeepLabV3+ (MobileNetV2)** | Pure CNN (ASPP) | 4.38 | **6.34** | **9.43** | **106.0** | 90.69 | 39.56 | 16.71 |
| **SegFormer-B0 (ADE20K)** | Hierarchical ViT | **3.72** | 6.87 | 12.35 | 80.9 | 90.25 | 38.20 | **14.46** |
| **DeepLabV3-MobileViT-Small** | Hybrid CNN + ViT | 6.36 | 10.74 | 23.01 | 43.5 | 89.52 | 35.54 | 24.50 |

> All four architectures exceed the **30 FPS (33.3 ms)** real-time control threshold.

### Visual Results

![Learning Dynamics](assets/learning_dynamics.png)

![Pareto Frontier](assets/pareto_4models.png)

![Per-Class IoU](assets/per_class_iou.png)

![XAI Comparison](assets/xai_preview.jpg)

---

## Architecture & SOLID Design

```text
x-edgenav/
├── configs/default_rugd.json         # Experiment & hyperparameter config
├── assets/                           # Benchmark figures for documentation
├── scripts/
│   ├── train_benchmark.py            # End-to-end training, profiling, ONNX & XAI
│   └── run_xai_and_export.py         # Run ONNX export + XAI from saved checkpoints
├── src/x_edgenav/
│   ├── config.py                     # SRP: Typed dataclasses & JSON loader
│   ├── pipeline.py                   # DIP: BenchmarkOrchestrator
│   ├── cli.py                        # CLI entry point (`x-edgenav`)
│   ├── data/                         # palette.py (O(1) LUT), splitter.py, transforms.py, dataset.py
│   ├── losses/                       # BaseSegmentationLoss, BatchPresentDiceLoss, ComboSegmentationLoss
│   ├── models/                       # BaseSegmentationModel (ABC), @ModelRegistry.register, cnn/hybrid/transformer
│   ├── evaluation/                   # BaseEvaluator, SemanticConfusionEvaluator, HardwareProfiler, HardwareReporter
│   ├── training/                     # EarlyStopping, CheckpointManager, TrainingEngine
│   ├── explainability/               # BaseExplainer, GradCAMExplainer, AttentionExplainer, XAIRunner
│   ├── export/                       # ONNXExporter (opset 17)
│   └── visualization/                # PublicationVisualizer & IEEE LaTeX table generator
└── tests/
    └── test_smoke.py                 # Unit tests for palette, splitter, config, metrics, registry & loss
```

### How SOLID Principles Are Applied

- **Single Responsibility (SRP):** Color mapping (`FastColorMapper`), scene-balanced splitting (`RUGDSceneSplitter`), loss calculation (`ComboSegmentationLoss`), training loop (`TrainingEngine`), hardware profiling (`HardwareProfiler`), ONNX export (`ONNXExporter`), and XAI (`XAIRunner`) live in dedicated single-purpose modules.
- **Open/Closed (OCP):** Add a new architecture via `@ModelRegistry.register("MyModel")` or a new attribution method by subclassing `BaseExplainer` without modifying `TrainingEngine`, `BenchmarkOrchestrator`, or `XAIRunner`.
- **Liskov Substitution (LSP):** All wrappers inherit `BaseSegmentationModel` and return identical `(B, num_classes, H, W)` logits, making them completely interchangeable across training, profiling, and ONNX export.
- **Interface Segregation (ISP):** Compact, role-specific ABCs (`BaseSegmentationModel`, `BaseSegmentationLoss`, `BaseEvaluator`, `BaseExplainer`) avoid forcing ViT models to expose CNN decoder hooks.
- **Dependency Inversion (DIP):** `TrainingEngine` and `BenchmarkOrchestrator` depend on abstract interfaces (`BaseSegmentationModel`, `BaseSegmentationLoss`, `BaseEvaluator`) rather than concrete implementations.

---

## Quickstart

### 1. Installation

```bash
git clone https://github.com/mbk2103/x-edgenav.git
cd x-edgenav
pip install -r requirements.txt
pip install -e .
```

### 2. Optional Hugging Face Token (via Environment Variable)

```bash
export HF_TOKEN="your_read_token"
```

### 3. Run Full Benchmark

Place RUGD under `./RUGD` or `./data/RUGD` (or `/kaggle/input` on Kaggle) and run:

```bash
python scripts/train_benchmark.py --config configs/default_rugd.json
```

Or override parameters via CLI:

```bash
x-edgenav --config configs/default_rugd.json --epochs 25 --save-dir ./outputs_x_edgenav
```

### 4. Re-run ONNX Export & XAI Only

```bash
python scripts/run_xai_and_export.py --config configs/default_rugd.json --save-dir ./outputs_x_edgenav
```

### 5. Run Unit Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

---

## License

This project is released under the [MIT License](LICENSE).
