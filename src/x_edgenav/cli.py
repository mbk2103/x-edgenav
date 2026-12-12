"""Command-line interface for X-EdgeNav benchmark training and XAI/ONNX export."""

import argparse
from typing import Optional, Sequence

from .config import ExperimentConfig
from .pipeline import BenchmarkOrchestrator


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="X-EdgeNav Lightweight Semantic Segmentation Benchmark")
    parser.add_argument("--config", type=str, default="configs/default_rugd.json", help="Path to JSON config file.")
    parser.add_argument("--mode", choices=["train", "xai-export"], default="train", help="Execution mode.")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs.")
    parser.add_argument("--max-samples", type=int, default=None, help="Override max dataset samples.")
    parser.add_argument("--save-dir", type=str, default=None, help="Override output directory.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    config = ExperimentConfig.from_json(args.config)
    if args.epochs is not None:
        config.training.epochs = args.epochs
    if args.max_samples is not None:
        config.data.max_samples = args.max_samples
    if args.save_dir is not None:
        config.output.save_dir = args.save_dir
        config.output.fig_dir = f"{args.save_dir}/figures"

    orchestrator = BenchmarkOrchestrator(config)
    if args.mode == "train":
        df = orchestrator.run_all()
        print(df.to_markdown(index=False))
    else:
        orchestrator.run_xai_and_export_only()


if __name__ == "__main__":
    main()
