from __future__ import annotations

import argparse
from pathlib import Path

from .config import PipelineConfig, load_config
from .run_experiment import run_pipeline as _run_pipeline


def run_pipeline(cfg: PipelineConfig, *, config_path: str | None = None) -> Path:
    """Backward-compatible pipeline entrypoint."""
    return _run_pipeline(cfg, config_path=config_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AnimalCLEF 2026 clustering pipeline")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional override for cfg.logging.save_dir",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.output_dir:
        cfg.logging.save_dir = str(Path(args.output_dir).expanduser())
    run_pipeline(cfg, config_path=str(Path(args.config).expanduser()))


if __name__ == "__main__":
    main()
