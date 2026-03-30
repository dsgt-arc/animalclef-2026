#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = WORKSPACE_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from animalclef_pipeline.job_monitor import (
    build_codex_exec_command,
    build_codex_prompt,
    default_codex_markdown_path,
    run_codex_exec,
    select_codex_mode,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Trigger a Codex review for a completed experiment run.")
    parser.add_argument("--run-dir", required=True, help="Experiment run directory")
    parser.add_argument("--workspace-root", default=None, help="Workspace root passed to Codex")
    parser.add_argument("--mode", choices=["auto", "review", "triage"], default="auto")
    parser.add_argument("--codex-bin", default="codex", help="Codex CLI binary")
    parser.add_argument("--model", default=None, help="Optional model override")
    parser.add_argument("--output-schema", default=None, help="Optional schema path for structured output")
    parser.add_argument("--output-path", default=None, help="Optional review output path")
    parser.add_argument("--markdown-path", default=None, help="Optional markdown companion output path")
    parser.add_argument("--dry-run", action="store_true", help="Print the resolved command and prompt path without invoking Codex")
    return parser


def _prompt_path(workspace_root: Path, mode: str) -> Path:
    prompt_name = "review_finished_experiment.md" if mode == "review" else "triage_failed_experiment.md"
    return workspace_root / "prompts" / "codex" / prompt_name


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    workspace_root = Path(args.workspace_root).expanduser() if args.workspace_root else Path.cwd()
    run_dir = Path(args.run_dir).expanduser()
    mode = select_codex_mode(run_dir, explicit_mode=args.mode)
    prompt_path = _prompt_path(workspace_root, mode)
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

    if args.dry_run:
        payload = {
            "mode": mode,
            "prompt_path": str(prompt_path),
            "output_path": str(output_path),
            "markdown_path": str(markdown_path),
            "command": build_codex_exec_command(
                workspace_root=workspace_root,
                output_schema_path=args.output_schema,
                output_path=output_path,
                codex_bin=args.codex_bin,
                model=args.model,
            ),
            "prompt": build_codex_prompt(
                base_prompt_path=prompt_path,
                run_dir=run_dir,
                workspace_root=workspace_root,
            ),
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    result = run_codex_exec(
        workspace_root=workspace_root,
        run_dir=run_dir,
        base_prompt_path=prompt_path,
        output_schema_path=args.output_schema,
        output_path=output_path,
        markdown_path=markdown_path,
        codex_bin=args.codex_bin,
        model=args.model,
    )
    return int(result.returncode)


if __name__ == "__main__":
    sys.exit(main())
