#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = WORKSPACE_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from animalclef_pipeline.job_monitor import (
    decide_watch_action,
    default_codex_markdown_path,
    run_codex_exec,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Monitor a SLURM job and optionally trigger Codex review.")
    parser.add_argument("--run-dir", required=True, help="Experiment run directory")
    parser.add_argument("--job-id", default=None, help="Optional SLURM job ID override")
    parser.add_argument("--poll-seconds", type=int, default=300, help="Polling interval when --watch is set")
    parser.add_argument(
        "--stale-after-seconds",
        type=int,
        default=900,
        help="Heartbeat age threshold before flagging the run as stale",
    )
    parser.add_argument("--watch", action="store_true", help="Poll until the run reaches a terminal or stale state")
    parser.add_argument("--invoke-codex", action="store_true", help="Trigger Codex when the run is review-ready or needs triage")
    parser.add_argument("--workspace-root", default=None, help="Workspace root passed to Codex")
    parser.add_argument("--codex-bin", default="codex", help="Codex CLI binary")
    parser.add_argument("--model", default=None, help="Optional Codex model override")
    parser.add_argument("--squeue-bin", default="squeue", help="squeue binary")
    parser.add_argument("--sacct-bin", default="sacct", help="sacct binary")
    parser.add_argument("--output-schema", default=None, help="Optional Codex output schema path")
    parser.add_argument("--output-path", default=None, help="Optional Codex review output path")
    parser.add_argument("--markdown-path", default=None, help="Optional Codex review markdown companion path")
    return parser


def _prompt_path(workspace_root: Path, codex_mode: str) -> Path:
    prompt_name = (
        "review_finished_experiment.md"
        if codex_mode == "review"
        else "triage_failed_experiment.md"
    )
    return workspace_root / "prompts" / "codex" / prompt_name


def _maybe_run_codex(args: argparse.Namespace, decision_state: dict[str, object]) -> None:
    if not args.invoke_codex or not decision_state.get("should_invoke_codex"):
        return
    codex_mode = str(decision_state["codex_mode"])
    workspace_root = Path(args.workspace_root).expanduser() if args.workspace_root else Path.cwd()
    run_dir = Path(args.run_dir).expanduser()
    output_path = (
        Path(args.output_path).expanduser()
        if args.output_path
        else run_dir / "_status" / "codex-review.json"
    )
    markdown_path = (
        Path(args.markdown_path).expanduser()
        if args.markdown_path
        else default_codex_markdown_path(output_path)
    )
    run_codex_exec(
        workspace_root=workspace_root,
        run_dir=run_dir,
        base_prompt_path=_prompt_path(workspace_root, codex_mode),
        output_schema_path=args.output_schema,
        output_path=output_path,
        markdown_path=markdown_path,
        codex_bin=args.codex_bin,
        model=args.model,
    )
    decision_state["codex_output_path"] = str(output_path)
    decision_state["codex_markdown_path"] = str(markdown_path)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)

    while True:
        decision = decide_watch_action(
            args.run_dir,
            job_id=args.job_id,
            stale_after_seconds=args.stale_after_seconds,
            squeue_bin=args.squeue_bin,
            sacct_bin=args.sacct_bin,
        )
        decision_dict = decision.to_dict()
        terminal = decision.state in {"succeeded", "failed", "stale_heartbeat", "unknown_terminal"}
        if terminal:
            _maybe_run_codex(args, decision_dict)
        print(json.dumps(decision_dict, indent=2, sort_keys=True))
        if not args.watch or terminal:
            return 0
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    sys.exit(main())
