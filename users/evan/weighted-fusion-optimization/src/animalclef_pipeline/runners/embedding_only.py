from __future__ import annotations

import argparse
import copy
from pathlib import Path

from ..config import PipelineConfig, load_config
from ..main import run_pipeline


def run_embedding_only(
    cfg: PipelineConfig,
    *,
    output_dir: str | Path | None = None,
    config_path: str | None = None,
) -> Path:
    run_cfg = copy.deepcopy(cfg)
    run_cfg.local.skip_matching = True
    if output_dir is not None:
        run_cfg.logging.save_dir = str(Path(output_dir).expanduser())
    return run_pipeline(run_cfg, config_path=config_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run embedding-only (global-only) pipeline")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--output-dir", type=str, default=None, help="Optional output override")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    run_embedding_only(
        cfg,
        output_dir=args.output_dir,
        config_path=str(Path(args.config).expanduser()),
    )


if __name__ == "__main__":
    main()

