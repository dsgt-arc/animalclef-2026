from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from animalclef_pipeline.job_monitor import decide_watch_action
from animalclef_pipeline.runtime_status import ExperimentStatusWriter


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]


def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _write_fake_command(path: Path, body: str) -> Path:
    path.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


class JobMonitorDecisionTests(unittest.TestCase):
    def test_running_job_with_fresh_heartbeat_stays_running(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_dir = Path(tmp_dir) / "run"
            run_dir.mkdir(parents=True)
            writer = ExperimentStatusWriter(output_dir=run_dir, experiment_name="monitor-running")
            writer.write_started(planned_datasets=["DatasetA"], datasets_total=1)
            writer.write_heartbeat(
                phase="running",
                current_dataset="DatasetA",
                dataset_stage="running",
                datasets_completed=0,
                datasets_total=1,
            )

            squeue_path = _write_fake_command(Path(tmp_dir) / "squeue", "printf '28123\\n'")
            sacct_path = _write_fake_command(Path(tmp_dir) / "sacct", "exit 0")
            decision = decide_watch_action(
                run_dir,
                job_id="28123",
                squeue_bin=str(squeue_path),
                sacct_bin=str(sacct_path),
            )

        self.assertEqual(decision.state, "running")
        self.assertFalse(decision.should_invoke_codex)

    def test_stale_heartbeat_without_completion_triggers_triage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_dir = Path(tmp_dir) / "run"
            run_dir.mkdir(parents=True)
            writer = ExperimentStatusWriter(output_dir=run_dir, experiment_name="monitor-stale")
            writer.write_started(planned_datasets=["DatasetA"], datasets_total=1)
            stale_timestamp = (
                datetime.now(timezone.utc) - timedelta(hours=1)
            ).isoformat().replace("+00:00", "Z")
            heartbeat_payload = {
                "schema_version": 1,
                "experiment_name": "monitor-stale",
                "output_dir": str(run_dir),
                "heartbeat_at": stale_timestamp,
                "job_id": "29999",
            }
            heartbeat_path = run_dir / "_status" / "heartbeat.json"
            heartbeat_path.parent.mkdir(parents=True, exist_ok=True)
            heartbeat_path.write_text(json.dumps(heartbeat_payload), encoding="utf-8")

            squeue_path = _write_fake_command(Path(tmp_dir) / "squeue", "exit 0")
            sacct_path = _write_fake_command(Path(tmp_dir) / "sacct", "printf 'FAILED\\n'")
            decision = decide_watch_action(
                run_dir,
                job_id="29999",
                stale_after_seconds=300,
                squeue_bin=str(squeue_path),
                sacct_bin=str(sacct_path),
            )

        self.assertEqual(decision.state, "stale_heartbeat")
        self.assertTrue(decision.should_invoke_codex)
        self.assertEqual(decision.codex_mode, "triage")

    def test_final_success_without_done_sentinel_is_review_ready(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_dir = Path(tmp_dir) / "run"
            run_dir.mkdir(parents=True)
            summary_path = run_dir / "summary.json"
            submission_path = run_dir / "submission.csv"
            registry_path = run_dir.parent / "experiment_registry.jsonl"
            summary_path.write_text("{}\n", encoding="utf-8")
            submission_path.write_text("image_id,cluster\n", encoding="utf-8")
            registry_path.write_text("{}\n", encoding="utf-8")
            writer = ExperimentStatusWriter(output_dir=run_dir, experiment_name="monitor-success")
            writer.write_final(
                state="succeeded",
                phase="finalizing",
                datasets_completed=1,
                datasets_total=1,
                current_dataset="DatasetA",
                selected_datasets=["DatasetA"],
                summary_path=summary_path,
                submission_path=submission_path,
                registry_path=registry_path,
            )
            writer.write_review_bundle(
                state="succeeded",
                selected_datasets=["DatasetA"],
                summary_path=summary_path,
                submission_path=submission_path,
                registry_path=registry_path,
            )
            decision = decide_watch_action(run_dir)

        self.assertEqual(decision.state, "succeeded")
        self.assertTrue(decision.should_invoke_codex)
        self.assertEqual(decision.codex_mode, "review")

    def test_missing_slurm_binaries_do_not_crash_watch_decision(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_dir = Path(tmp_dir) / "run"
            writer = ExperimentStatusWriter(output_dir=run_dir, experiment_name="missing-slurm")
            writer.write_started(planned_datasets=["DatasetA"], datasets_total=1)
            decision = decide_watch_action(
                run_dir,
                job_id="40001",
                squeue_bin=str(Path(tmp_dir) / "missing-squeue"),
                sacct_bin=str(Path(tmp_dir) / "missing-sacct"),
            )

        self.assertEqual(decision.state, "unknown")
        self.assertIn("squeue:", " ".join(decision.slurm["errors"]))
        self.assertIn("sacct:", " ".join(decision.slurm["errors"]))


class MonitorScriptTests(unittest.TestCase):
    def test_codex_review_dry_run_selects_triage_prompt_on_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_dir = Path(tmp_dir) / "run"
            writer = ExperimentStatusWriter(output_dir=run_dir, experiment_name="dry-run-failure")
            writer.write_final(
                state="failed",
                phase="dataset",
                error={"type": "RuntimeError", "message": "boom"},
            )
            writer.touch_done(success=False)
            schema_path = WORKSPACE_ROOT / "schemas" / "codex" / "review_result.schema.json"
            cmd = [
                sys.executable,
                str(WORKSPACE_ROOT / "scripts" / "monitor" / "codex_review_finished_job.py"),
                "--run-dir",
                str(run_dir),
                "--workspace-root",
                str(WORKSPACE_ROOT),
                "--output-schema",
                str(schema_path),
                "--dry-run",
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, check=False, cwd=WORKSPACE_ROOT)
            payload = json.loads(result.stdout)

        self.assertEqual(result.returncode, 0)
        self.assertEqual(payload["mode"], "triage")
        self.assertTrue(payload["prompt_path"].endswith("triage_failed_experiment.md"))
        self.assertIn("--output-schema", payload["command"])

    def test_watch_script_reports_running_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_dir = Path(tmp_dir) / "run"
            writer = ExperimentStatusWriter(output_dir=run_dir, experiment_name="watch-script")
            writer.write_started(planned_datasets=["DatasetA"], datasets_total=1)
            writer.write_heartbeat(
                phase="running",
                current_dataset="DatasetA",
                dataset_stage="running",
                datasets_completed=0,
                datasets_total=1,
            )
            squeue_path = _write_fake_command(Path(tmp_dir) / "squeue", "printf '30001\\n'")
            sacct_path = _write_fake_command(Path(tmp_dir) / "sacct", "exit 0")
            env = os.environ.copy()
            env["PYTHONPATH"] = f"{WORKSPACE_ROOT / 'src'}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)
            cmd = [
                sys.executable,
                str(WORKSPACE_ROOT / "scripts" / "monitor" / "watch_slurm_job.py"),
                "--run-dir",
                str(run_dir),
                "--job-id",
                "30001",
                "--squeue-bin",
                str(squeue_path),
                "--sacct-bin",
                str(sacct_path),
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, check=False, cwd=WORKSPACE_ROOT, env=env)
            payload = json.loads(result.stdout)

        self.assertEqual(result.returncode, 0)
        self.assertEqual(payload["state"], "running")
        self.assertFalse(payload["should_invoke_codex"])

    def test_common_job_status_auto_runs_codex_review_on_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_dir = Path(tmp_dir) / "run"
            run_dir.mkdir(parents=True)
            summary_path = run_dir / "summary.json"
            submission_path = run_dir / "submission.csv"
            registry_path = run_dir.parent / "experiment_registry.jsonl"
            summary_path.write_text("{}\n", encoding="utf-8")
            submission_path.write_text("image_id,cluster\n", encoding="utf-8")
            registry_path.write_text("{}\n", encoding="utf-8")

            writer = ExperimentStatusWriter(
                output_dir=run_dir,
                experiment_name="shell-auto-review",
                config_path="experiments/test/config.yaml",
            )
            writer.write_final(
                state="succeeded",
                phase="finalizing",
                datasets_completed=1,
                datasets_total=1,
                current_dataset="DatasetA",
                selected_datasets=["DatasetA"],
                summary_path=summary_path,
                submission_path=submission_path,
                registry_path=registry_path,
            )
            writer.write_review_bundle(
                state="succeeded",
                selected_datasets=["DatasetA"],
                summary_path=summary_path,
                submission_path=submission_path,
                registry_path=registry_path,
            )

            _write_fake_command(
                Path(tmp_dir) / "codex",
                """
output=""
while [ "$#" -gt 0 ]; do
  if [ "$1" = "-o" ]; then
    shift
    output="$1"
  fi
  shift
done
if [ -z "$output" ]; then
  echo "missing -o output path" >&2
  exit 2
fi
prompt="$(cat)"
mkdir -p "$(dirname "$output")"
printf '%s\n' "$prompt" > "${output}.prompt.txt"
printf '%s\n' '{"status":"valid","decision_impact":"keep_diagnostic","summary":"automatic review ran","findings":["prompt captured"],"recommended_next_action":"none","working_knowledge_change":"no change"}' > "$output"
""".strip(),
            )

            env = os.environ.copy()
            env["PATH"] = f"{tmp_dir}{os.pathsep}{env.get('PATH', '')}".rstrip(os.pathsep)
            env["PYTHONPATH"] = f"{WORKSPACE_ROOT / 'src'}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)
            cmd = f"""
source "{WORKSPACE_ROOT / 'scripts' / 'slurm' / 'common_job_status.sh'}"
export AC_WORKSPACE_ROOT="{WORKSPACE_ROOT}"
ac_status_init "{run_dir}" "shell-auto-review" "experiments/test/config.yaml"
ac_status_finish 0
"""
            result = subprocess.run(
                ["bash", "-lc", cmd],
                capture_output=True,
                text=True,
                check=False,
                cwd=WORKSPACE_ROOT,
                env=env,
            )

            review_path = run_dir / "_status" / "codex-review.json"
            prompt_path = run_dir / "_status" / "codex-review.json.prompt.txt"
            done_ok_exists = (run_dir / "_status" / "done.ok").exists()
            review_exists = review_path.exists()
            stdout_log_exists = (run_dir / "_status" / "codex-review.stdout.log").exists()
            stderr_log_exists = (run_dir / "_status" / "codex-review.stderr.log").exists()
            prompt_exists = prompt_path.exists()
            review_payload = _read_json(review_path) if review_exists else {}
            prompt_text = prompt_path.read_text(encoding="utf-8") if prompt_exists else ""

        self.assertEqual(result.returncode, 0)
        self.assertTrue(done_ok_exists)
        self.assertTrue(review_exists)
        self.assertTrue(stdout_log_exists)
        self.assertTrue(stderr_log_exists)
        self.assertTrue(prompt_exists)
        self.assertEqual(review_payload["status"], "valid")
        self.assertIn("Read `_status/review_bundle.json` first.", prompt_text)


if __name__ == "__main__":
    unittest.main()
