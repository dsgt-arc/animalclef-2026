from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


TERMINAL_SLURM_STATES = {
    "BOOT_FAIL",
    "CANCELLED",
    "COMPLETED",
    "DEADLINE",
    "FAILED",
    "NODE_FAIL",
    "OUT_OF_MEMORY",
    "PREEMPTED",
    "TIMEOUT",
}


@dataclass
class StatusSnapshot:
    run_dir: str
    status_dir: str
    started: dict[str, Any] | None
    heartbeat: dict[str, Any] | None
    progress: dict[str, Any] | None
    final: dict[str, Any] | None
    review_bundle: dict[str, Any] | None
    done_ok: bool
    done_fail: bool

    @property
    def job_id(self) -> str | None:
        for payload in (self.final, self.heartbeat, self.progress, self.started):
            if payload and payload.get("job_id"):
                return str(payload["job_id"])
        return None


@dataclass
class SlurmProbeResult:
    job_id: str | None
    queue_state: str | None
    accounting_state: str | None
    is_running: bool
    errors: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class WatchDecision:
    state: str
    reason: str
    should_invoke_codex: bool
    codex_mode: str | None
    heartbeat_stale: bool
    job_id: str | None
    slurm: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
        }


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _parse_timestamp(raw: str | None) -> datetime | None:
    if not raw:
        return None
    normalized = str(raw).replace("Z", "+00:00")
    return datetime.fromisoformat(normalized)


def load_status_snapshot(run_dir: str | Path) -> StatusSnapshot:
    run_root = Path(run_dir).expanduser()
    status_dir = run_root / "_status"
    return StatusSnapshot(
        run_dir=str(run_root),
        status_dir=str(status_dir),
        started=_read_json(status_dir / "started.json"),
        heartbeat=_read_json(status_dir / "heartbeat.json"),
        progress=_read_json(status_dir / "progress.json"),
        final=_read_json(status_dir / "final.json"),
        review_bundle=_read_json(status_dir / "review_bundle.json"),
        done_ok=(status_dir / "done.ok").exists(),
        done_fail=(status_dir / "done.fail").exists(),
    )


def heartbeat_is_stale(
    snapshot: StatusSnapshot,
    *,
    now: datetime | None = None,
    stale_after_seconds: int = 900,
) -> bool:
    if snapshot.heartbeat is None:
        return False
    heartbeat_at = _parse_timestamp(snapshot.heartbeat.get("heartbeat_at"))
    if heartbeat_at is None:
        return False
    now_utc = now or datetime.now(timezone.utc)
    if heartbeat_at.tzinfo is None:
        heartbeat_at = heartbeat_at.replace(tzinfo=timezone.utc)
    return (now_utc - heartbeat_at).total_seconds() > stale_after_seconds


def _run_command(args: list[str]) -> tuple[int, str, str]:
    try:
        result = subprocess.run(args, capture_output=True, text=True, check=False)
    except FileNotFoundError as exc:
        return 127, "", str(exc)
    return result.returncode, result.stdout.strip(), result.stderr.strip()


def probe_slurm_state(
    job_id: str | None,
    *,
    squeue_bin: str = "squeue",
    sacct_bin: str = "sacct",
) -> SlurmProbeResult:
    if not job_id:
        return SlurmProbeResult(
            job_id=None,
            queue_state=None,
            accounting_state=None,
            is_running=False,
            errors=[],
        )

    errors: list[str] = []
    queue_state: str | None = None
    accounting_state: str | None = None

    squeue_rc, squeue_out, squeue_err = _run_command([squeue_bin, "-j", str(job_id), "-h"])
    if squeue_rc == 0:
        queue_state = "RUNNING" if squeue_out else None
    elif squeue_err:
        errors.append(f"squeue: {squeue_err}")

    sacct_rc, sacct_out, sacct_err = _run_command(
        [sacct_bin, "-j", str(job_id), "--format=State", "--parsable2", "--noheader"]
    )
    if sacct_rc == 0 and sacct_out:
        states = [line.split("|", 1)[0].strip() for line in sacct_out.splitlines() if line.strip()]
        if states:
            accounting_state = states[0]
    elif sacct_err:
        errors.append(f"sacct: {sacct_err}")

    is_running = queue_state is not None
    return SlurmProbeResult(
        job_id=str(job_id),
        queue_state=queue_state,
        accounting_state=accounting_state,
        is_running=is_running,
        errors=errors,
    )


def decide_watch_action(
    run_dir: str | Path,
    *,
    job_id: str | None = None,
    stale_after_seconds: int = 900,
    now: datetime | None = None,
    squeue_bin: str = "squeue",
    sacct_bin: str = "sacct",
) -> WatchDecision:
    snapshot = load_status_snapshot(run_dir)
    resolved_job_id = job_id or snapshot.job_id
    slurm_probe = probe_slurm_state(
        resolved_job_id,
        squeue_bin=squeue_bin,
        sacct_bin=sacct_bin,
    )
    stale = heartbeat_is_stale(snapshot, now=now, stale_after_seconds=stale_after_seconds)
    final_state = (snapshot.final or {}).get("state")

    if snapshot.done_ok or final_state == "succeeded":
        return WatchDecision(
            state="succeeded",
            reason="Run completed successfully and is ready for review.",
            should_invoke_codex=True,
            codex_mode="review",
            heartbeat_stale=stale,
            job_id=resolved_job_id,
            slurm=slurm_probe.to_dict(),
        )

    if snapshot.done_fail or final_state in {"failed", "cancelled"}:
        return WatchDecision(
            state="failed",
            reason="Run failed and should be triaged.",
            should_invoke_codex=True,
            codex_mode="triage",
            heartbeat_stale=stale,
            job_id=resolved_job_id,
            slurm=slurm_probe.to_dict(),
        )

    if slurm_probe.is_running:
        return WatchDecision(
            state="running",
            reason="SLURM still reports the job as running.",
            should_invoke_codex=False,
            codex_mode=None,
            heartbeat_stale=stale,
            job_id=resolved_job_id,
            slurm=slurm_probe.to_dict(),
        )

    if stale:
        return WatchDecision(
            state="stale_heartbeat",
            reason="Heartbeat is stale and no successful completion sentinel was found.",
            should_invoke_codex=True,
            codex_mode="triage",
            heartbeat_stale=True,
            job_id=resolved_job_id,
            slurm=slurm_probe.to_dict(),
        )

    if slurm_probe.accounting_state in TERMINAL_SLURM_STATES:
        return WatchDecision(
            state="unknown_terminal",
            reason=(
                "SLURM reports a terminal state but the run is missing completion sentinels or final status."
            ),
            should_invoke_codex=True,
            codex_mode="triage",
            heartbeat_stale=stale,
            job_id=resolved_job_id,
            slurm=slurm_probe.to_dict(),
        )

    return WatchDecision(
        state="unknown",
        reason="No terminal artifacts or reliable SLURM state were found yet.",
        should_invoke_codex=False,
        codex_mode=None,
        heartbeat_stale=stale,
        job_id=resolved_job_id,
        slurm=slurm_probe.to_dict(),
    )


def select_codex_mode(run_dir: str | Path, *, explicit_mode: str = "auto") -> str:
    if explicit_mode in {"review", "triage"}:
        return explicit_mode

    snapshot = load_status_snapshot(run_dir)
    final_state = (snapshot.final or {}).get("state")
    if snapshot.done_fail or final_state in {"failed", "cancelled"}:
        return "triage"
    return "review"


def build_codex_prompt(
    *,
    base_prompt_path: str | Path,
    run_dir: str | Path,
    workspace_root: str | Path,
) -> str:
    base_prompt = Path(base_prompt_path).read_text(encoding="utf-8").rstrip()
    return (
        f"{base_prompt}\n\n"
        f"Workspace root: {Path(workspace_root).expanduser()}\n"
        f"Run directory: {Path(run_dir).expanduser()}\n"
        f"Read `_status/review_bundle.json` first before opening other artifacts.\n"
    )


def build_codex_exec_command(
    *,
    workspace_root: str | Path,
    output_schema_path: str | Path | None,
    output_path: str | Path,
    codex_bin: str = "codex",
    model: str | None = None,
) -> list[str]:
    command = [
        codex_bin,
        "exec",
        "--ephemeral",
        "--full-auto",
        "-C",
        str(Path(workspace_root).expanduser()),
        "-o",
        str(Path(output_path).expanduser()),
    ]
    if output_schema_path is not None:
        command.extend(["--output-schema", str(Path(output_schema_path).expanduser())])
    if model:
        command.extend(["-m", model])
    command.append("-")
    return command


def default_codex_markdown_path(output_path: str | Path) -> Path:
    output = Path(output_path).expanduser()
    if output.suffix:
        return output.with_suffix(".md")
    return output.parent / f"{output.name}.md"


def render_codex_review_markdown(
    review_payload: dict[str, Any],
    *,
    source_json_path: str | Path | None = None,
) -> str:
    status = str(review_payload.get("status", "unknown"))
    decision_impact = str(review_payload.get("decision_impact", "unknown"))
    summary = str(review_payload.get("summary", "")).strip()
    findings = review_payload.get("findings") or []
    recommended_next_action = str(review_payload.get("recommended_next_action", "")).strip()
    working_knowledge_change = str(review_payload.get("working_knowledge_change", "")).strip()

    lines = [
        "# Codex Review",
        "",
        f"- Status: `{status}`",
        f"- Decision Impact: `{decision_impact}`",
    ]
    if source_json_path is not None:
        lines.append(f"- Source JSON: `{Path(source_json_path).expanduser()}`")
    lines.extend(
        [
            "",
            "## Summary",
            "",
            summary or "_No summary provided._",
            "",
            "## Findings",
            "",
        ]
    )
    if findings:
        lines.extend(f"- {str(finding).strip()}" for finding in findings)
    else:
        lines.append("- None recorded.")
    lines.extend(
        [
            "",
            "## Recommended Next Action",
            "",
            recommended_next_action or "_No recommendation provided._",
            "",
            "## Working Knowledge Change",
            "",
            working_knowledge_change or "_No working-knowledge note provided._",
            "",
        ]
    )
    return "\n".join(lines)


def write_codex_review_markdown(
    *,
    output_path: str | Path,
    markdown_path: str | Path | None = None,
) -> Path:
    output = Path(output_path).expanduser()
    payload = _read_json(output)
    if payload is None:
        raise FileNotFoundError(f"Codex review JSON not found: {output}")
    destination = (
        Path(markdown_path).expanduser()
        if markdown_path is not None
        else default_codex_markdown_path(output)
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        render_codex_review_markdown(payload, source_json_path=output),
        encoding="utf-8",
    )
    return destination


def run_codex_exec(
    *,
    workspace_root: str | Path,
    run_dir: str | Path,
    base_prompt_path: str | Path,
    output_schema_path: str | Path | None,
    output_path: str | Path,
    markdown_path: str | Path | None = None,
    codex_bin: str = "codex",
    model: str | None = None,
) -> subprocess.CompletedProcess[str]:
    command = build_codex_exec_command(
        workspace_root=workspace_root,
        output_schema_path=output_schema_path,
        output_path=output_path,
        codex_bin=codex_bin,
        model=model,
    )
    prompt = build_codex_prompt(
        base_prompt_path=base_prompt_path,
        run_dir=run_dir,
        workspace_root=workspace_root,
    )
    result = subprocess.run(command, input=prompt, text=True, check=False)
    if result.returncode == 0:
        try:
            write_codex_review_markdown(
                output_path=output_path,
                markdown_path=markdown_path,
            )
        except Exception as exc:  # pragma: no cover - best-effort companion artifact
            print(
                f"Warning: failed to write Codex markdown review companion: {exc}",
                file=sys.stderr,
            )
    return result
