from __future__ import annotations

import argparse
import json
import os
import socket
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


STATUS_SCHEMA_VERSION = 1


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _normalize_path(path: str | Path | None) -> str | None:
    if path is None:
        return None
    return str(Path(path).expanduser())


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _write_json_atomic(path: Path, data: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as tmp:
        json.dump(data, tmp, indent=2, sort_keys=True)
        tmp.write("\n")
        tmp_path = Path(tmp.name)
    tmp_path.replace(path)
    return path


def _discover_log_paths(output_dir: Path) -> list[str]:
    candidates: list[Path] = []
    seen: set[Path] = set()
    roots = [output_dir, output_dir.parent]
    patterns = ("slurm-*.out", "slurm-*.err", "run-*.log")
    for root in roots:
        if not root.exists():
            continue
        for pattern in patterns:
            for path in sorted(root.glob(pattern)):
                resolved = path.resolve()
                if resolved in seen:
                    continue
                seen.add(resolved)
                candidates.append(path)
    return [str(path) for path in candidates]


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(exist_ok=True)
    return path


class ExperimentStatusWriter:
    def __init__(
        self,
        *,
        output_dir: str | Path,
        experiment_name: str,
        config_path: str | None = None,
    ) -> None:
        self.output_dir = Path(output_dir).expanduser()
        self.status_dir = self.output_dir / "_status"
        self.experiment_name = str(experiment_name)
        self.config_path = _normalize_path(config_path)
        self.status_dir.mkdir(parents=True, exist_ok=True)

    @property
    def started_path(self) -> Path:
        return self.status_dir / "started.json"

    @property
    def heartbeat_path(self) -> Path:
        return self.status_dir / "heartbeat.json"

    @property
    def progress_path(self) -> Path:
        return self.status_dir / "progress.json"

    @property
    def final_path(self) -> Path:
        return self.status_dir / "final.json"

    @property
    def review_bundle_path(self) -> Path:
        return self.status_dir / "review_bundle.json"

    @property
    def done_ok_path(self) -> Path:
        return self.status_dir / "done.ok"

    @property
    def done_fail_path(self) -> Path:
        return self.status_dir / "done.fail"

    def _started_at(self) -> str:
        for path in (self.final_path, self.progress_path, self.started_path):
            payload = _read_json(path)
            if payload and payload.get("started_at"):
                return str(payload["started_at"])
        return _utcnow_iso()

    def _base_payload(self) -> dict[str, Any]:
        return {
            "schema_version": STATUS_SCHEMA_VERSION,
            "experiment_name": self.experiment_name,
            "config_path": self.config_path,
            "output_dir": str(self.output_dir),
            "status_dir": str(self.status_dir),
            "job_id": os.environ.get("SLURM_JOB_ID"),
            "array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
            "hostname": socket.gethostname(),
            "started_at": self._started_at(),
        }

    def write_started(
        self,
        *,
        planned_datasets: list[str] | None = None,
        datasets_total: int | None = None,
        message: str | None = None,
        source: str = "pipeline",
    ) -> Path:
        payload = self._base_payload()
        payload.update(
            {
                "state": "running",
                "phase": "bootstrap",
                "datasets_total": datasets_total,
                "planned_datasets": list(planned_datasets or []),
                "message": message,
                "last_updated_at": _utcnow_iso(),
                "status_source": source,
            }
        )
        return _write_json_atomic(self.started_path, payload)

    def write_heartbeat(
        self,
        *,
        phase: str = "running",
        current_dataset: str | None = None,
        dataset_stage: str | None = None,
        datasets_completed: int | None = None,
        datasets_total: int | None = None,
        message: str | None = None,
        source: str = "shell",
    ) -> Path:
        payload = self._base_payload()
        payload.update(
            {
                "state": "running",
                "phase": phase,
                "current_dataset": current_dataset,
                "dataset_stage": dataset_stage,
                "datasets_completed": datasets_completed,
                "datasets_total": datasets_total,
                "message": message,
                "heartbeat_at": _utcnow_iso(),
                "status_source": source,
            }
        )
        return _write_json_atomic(self.heartbeat_path, payload)

    def write_progress(
        self,
        *,
        phase: str,
        current_dataset: str | None = None,
        dataset_stage: str | None = None,
        datasets_completed: int | None = None,
        datasets_total: int | None = None,
        selected_datasets: list[str] | None = None,
        message: str | None = None,
        source: str = "pipeline",
    ) -> Path:
        payload = self._base_payload()
        payload.update(
            {
                "state": "running",
                "phase": phase,
                "current_dataset": current_dataset,
                "dataset_stage": dataset_stage,
                "datasets_completed": datasets_completed,
                "datasets_total": datasets_total,
                "selected_datasets": list(selected_datasets or []),
                "message": message,
                "last_updated_at": _utcnow_iso(),
                "status_source": source,
            }
        )
        return _write_json_atomic(self.progress_path, payload)

    def write_final(
        self,
        *,
        state: str,
        phase: str,
        datasets_completed: int | None = None,
        datasets_total: int | None = None,
        current_dataset: str | None = None,
        selected_datasets: list[str] | None = None,
        summary_path: str | Path | None = None,
        submission_path: str | Path | None = None,
        registry_path: str | Path | None = None,
        partial_submission: bool | None = None,
        error: dict[str, Any] | None = None,
        exit_code: int | None = None,
        message: str | None = None,
        source: str = "pipeline",
    ) -> Path:
        payload = self._base_payload()
        payload.update(
            {
                "state": state,
                "phase": phase,
                "current_dataset": current_dataset,
                "datasets_completed": datasets_completed,
                "datasets_total": datasets_total,
                "selected_datasets": list(selected_datasets or []),
                "summary_path": _normalize_path(summary_path),
                "submission_path": _normalize_path(submission_path),
                "registry_path": _normalize_path(registry_path),
                "partial_submission": bool(partial_submission) if partial_submission is not None else None,
                "error": error,
                "exit_code": exit_code,
                "message": message,
                "finished_at": _utcnow_iso(),
                "status_source": source,
            }
        )
        return _write_json_atomic(self.final_path, payload)

    def _review_bundle_payload(
        self,
        *,
        state: str,
        selected_datasets: list[str] | None = None,
        summary_path: str | Path | None = None,
        submission_path: str | Path | None = None,
        registry_path: str | Path | None = None,
        partial_submission: bool = False,
        error: dict[str, Any] | None = None,
        suspicious_signals: list[str] | None = None,
        expect_summary: bool = True,
        expect_submission: bool = True,
        expect_registry: bool = True,
    ) -> dict[str, Any]:
        summary_path_norm = _normalize_path(summary_path)
        submission_path_norm = _normalize_path(submission_path)
        registry_path_norm = _normalize_path(registry_path)
        signals = list(suspicious_signals or [])
        if partial_submission:
            signals.append("partial_submission")
        if state != "succeeded":
            signals.append(f"final_state:{state}")
        if expect_summary and (summary_path_norm is None or not Path(summary_path_norm).exists()):
            signals.append("missing_summary")
        if expect_submission and (submission_path_norm is None or not Path(submission_path_norm).exists()):
            signals.append("missing_submission")
        if expect_registry and (registry_path_norm is None or not Path(registry_path_norm).exists()):
            signals.append("missing_registry")
        deduped_signals = sorted({signal for signal in signals if signal})
        log_paths = _discover_log_paths(self.output_dir)
        review_ready = state == "succeeded" and not any(
            signal in {"missing_summary", "missing_submission", "missing_registry"}
            for signal in deduped_signals
        )
        return {
            "schema_version": STATUS_SCHEMA_VERSION,
            "review_ready": review_ready,
            "recommended_prompt": (
                "review_finished_experiment" if review_ready else "triage_failed_experiment"
            ),
            "primary_metric": "ARI",
            "experiment_name": self.experiment_name,
            "output_dir": str(self.output_dir),
            "status_dir": str(self.status_dir),
            "config_path": self.config_path,
            "summary_path": summary_path_norm,
            "submission_path": submission_path_norm,
            "registry_path": registry_path_norm,
            "final_status_path": str(self.final_path),
            "selected_datasets": list(selected_datasets or []),
            "partial_submission": bool(partial_submission),
            "log_paths": log_paths,
            "artifacts_present": sorted(
                [
                    name
                    for name, path in (
                        ("summary.json", summary_path_norm),
                        ("submission.csv", submission_path_norm),
                        ("experiment_registry.jsonl", registry_path_norm),
                    )
                    if path and Path(path).exists()
                ]
            ),
            "expected_artifacts": {
                "summary": bool(expect_summary),
                "submission": bool(expect_submission),
                "registry": bool(expect_registry),
            },
            "suspicious_signals": deduped_signals,
            "error": error,
            "generated_at": _utcnow_iso(),
        }

    def write_review_bundle(
        self,
        *,
        state: str,
        selected_datasets: list[str] | None = None,
        summary_path: str | Path | None = None,
        submission_path: str | Path | None = None,
        registry_path: str | Path | None = None,
        partial_submission: bool = False,
        error: dict[str, Any] | None = None,
        suspicious_signals: list[str] | None = None,
        expect_summary: bool = True,
        expect_submission: bool = True,
        expect_registry: bool = True,
    ) -> Path:
        payload = self._review_bundle_payload(
            state=state,
            selected_datasets=selected_datasets,
            summary_path=summary_path,
            submission_path=submission_path,
            registry_path=registry_path,
            partial_submission=partial_submission,
            error=error,
            suspicious_signals=suspicious_signals,
            expect_summary=expect_summary,
            expect_submission=expect_submission,
            expect_registry=expect_registry,
        )
        return _write_json_atomic(self.review_bundle_path, payload)

    def touch_done(self, *, success: bool) -> Path:
        return _touch(self.done_ok_path if success else self.done_fail_path)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AnimalCLEF runtime status utilities")
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--output-dir", required=True, help="Run output directory")
    common.add_argument("--experiment-name", required=True, help="Experiment name")
    common.add_argument("--config-path", default=None, help="Path to config file")

    started = sub.add_parser("job-started", parents=[common], help="Write started.json")
    started.add_argument("--datasets-total", type=int, default=None)
    started.add_argument("--planned-datasets", nargs="*", default=None)
    started.add_argument("--message", default=None)

    heartbeat = sub.add_parser("heartbeat", parents=[common], help="Write heartbeat.json")
    heartbeat.add_argument("--phase", default="running")
    heartbeat.add_argument("--current-dataset", default=None)
    heartbeat.add_argument("--dataset-stage", default=None)
    heartbeat.add_argument("--datasets-completed", type=int, default=None)
    heartbeat.add_argument("--datasets-total", type=int, default=None)
    heartbeat.add_argument("--message", default=None)

    final = sub.add_parser("job-final", parents=[common], help="Write final.json and review bundle")
    final.add_argument("--state", choices=["succeeded", "failed", "cancelled"], required=True)
    final.add_argument("--phase", default="finalizing")
    final.add_argument("--datasets-completed", type=int, default=None)
    final.add_argument("--datasets-total", type=int, default=None)
    final.add_argument("--current-dataset", default=None)
    final.add_argument("--selected-datasets", nargs="*", default=None)
    final.add_argument("--summary-path", default=None)
    final.add_argument("--submission-path", default=None)
    final.add_argument("--registry-path", default=None)
    final.add_argument("--partial-submission", action="store_true")
    final.add_argument("--exit-code", type=int, default=None)
    final.add_argument("--message", default=None)
    final.add_argument("--error-message", default=None)
    final.add_argument("--error-type", default=None)
    final.add_argument(
        "--suspicious-signal",
        action="append",
        default=[],
        help="Repeatable suspicious-signal entry to attach to the review bundle",
    )
    final.add_argument(
        "--no-expect-summary",
        action="store_true",
        help="Do not require summary_path to exist for review readiness",
    )
    final.add_argument(
        "--no-expect-submission",
        action="store_true",
        help="Do not require submission_path to exist for review readiness",
    )
    final.add_argument(
        "--no-expect-registry",
        action="store_true",
        help="Do not require registry_path to exist for review readiness",
    )

    return parser


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    writer = ExperimentStatusWriter(
        output_dir=args.output_dir,
        experiment_name=args.experiment_name,
        config_path=args.config_path,
    )

    if args.command == "job-started":
        writer.write_started(
            planned_datasets=args.planned_datasets,
            datasets_total=args.datasets_total,
            message=args.message,
            source="shell",
        )
        return

    if args.command == "heartbeat":
        writer.write_heartbeat(
            phase=args.phase,
            current_dataset=args.current_dataset,
            dataset_stage=args.dataset_stage,
            datasets_completed=args.datasets_completed,
            datasets_total=args.datasets_total,
            message=args.message,
            source="shell",
        )
        return

    if args.command == "job-final":
        error = None
        if args.error_message or args.error_type:
            error = {
                "type": args.error_type or "JobExitError",
                "message": args.error_message or "",
            }
        writer.write_final(
            state=args.state,
            phase=args.phase,
            datasets_completed=args.datasets_completed,
            datasets_total=args.datasets_total,
            current_dataset=args.current_dataset,
            selected_datasets=args.selected_datasets,
            summary_path=args.summary_path,
            submission_path=args.submission_path,
            registry_path=args.registry_path,
            partial_submission=args.partial_submission,
            error=error,
            exit_code=args.exit_code,
            message=args.message,
            source="shell",
        )
        writer.write_review_bundle(
            state=args.state,
            selected_datasets=args.selected_datasets,
            summary_path=args.summary_path,
            submission_path=args.submission_path,
            registry_path=args.registry_path,
            partial_submission=args.partial_submission,
            error=error,
            suspicious_signals=args.suspicious_signal,
            expect_summary=not args.no_expect_summary,
            expect_submission=not args.no_expect_submission,
            expect_registry=not args.no_expect_registry,
        )
        return

    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
