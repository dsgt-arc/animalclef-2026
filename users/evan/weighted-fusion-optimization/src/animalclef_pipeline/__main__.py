from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import load_config


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AnimalCLEF pipeline CLI")
    sub = parser.add_subparsers(dest="command")

    run_p = sub.add_parser("run", help="Run single-fold pipeline")
    run_p.add_argument("--config", type=str, required=True, help="Path to YAML config")
    run_p.add_argument("--output-dir", type=str, default=None, help="Optional output override")

    cv_p = sub.add_parser("cross-val", help="Run cross-validation")
    cv_p.add_argument("--config", type=str, required=True, help="Path to YAML config")
    cv_p.add_argument("--output-dir", type=str, default=None, help="Optional output override")
    cv_p.add_argument(
        "--folds",
        type=str,
        default=None,
        help="Comma-separated fold indices to run (e.g. '0,2,4'). Default: all.",
    )

    pb_p = sub.add_parser("pair-bench", help="Build/evaluate fixed pair benchmark")
    pb_p.add_argument("--config", type=str, required=True, help="Path to YAML config")
    pb_p.add_argument("--output-dir", type=str, default=None, help="Optional output override")

    eo_p = sub.add_parser("embed-only", help="Run global-only embedding fast path")
    eo_p.add_argument("--config", type=str, required=True, help="Path to YAML config")
    eo_p.add_argument("--output-dir", type=str, default=None, help="Optional output override")

    return parser


def _normalize_argv(argv: list[str]) -> list[str]:
    commands = {"run", "cross-val", "pair-bench", "embed-only", "-h", "--help"}
    if not argv:
        return argv
    # Backward compatibility: `python -m animalclef_pipeline --config ...`
    if argv[0] not in commands and argv[0].startswith("-"):
        return ["run", *argv]
    return argv


def main(argv: list[str] | None = None) -> None:
    argv_list = list(sys.argv[1:] if argv is None else argv)
    argv_list = _normalize_argv(argv_list)

    parser = _parser()
    if not argv_list:
        parser.print_help()
        return
    args = parser.parse_args(argv_list)

    if args.command == "run":
        cfg = load_config(args.config)
        from .main import run_pipeline

        if args.output_dir:
            cfg.logging.save_dir = str(Path(args.output_dir).expanduser())
        run_pipeline(cfg, config_path=str(Path(args.config).expanduser()))
        return

    if args.command == "cross-val":
        cfg = load_config(args.config)
        from .runners.cross_val import run_cross_validation

        folds = None
        if args.folds:
            folds = [int(x.strip()) for x in args.folds.split(",") if x.strip()]
        run_cross_validation(cfg, output_dir=args.output_dir, folds=folds)
        return

    if args.command == "pair-bench":
        cfg = load_config(args.config)
        from .runners.pair_benchmark import run_pair_benchmark

        run_pair_benchmark(cfg, output_dir=args.output_dir)
        return

    if args.command == "embed-only":
        cfg = load_config(args.config)
        from .runners.embedding_only import run_embedding_only

        run_embedding_only(
            cfg,
            output_dir=args.output_dir,
            config_path=str(Path(args.config).expanduser()),
        )
        return

    parser.error(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
