from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_DIR = (
    REPO_ROOT
    / "experiments/05-local-matching/004-salamander-a0-wildfusion-ladder"
)
LAUNCHER = EXPERIMENT_DIR / "submit_selected_phase.sbatch"


class Sal17SubmitPhaseLauncherTests(unittest.TestCase):
    def _run_launcher(self, extra_env: dict[str, str]) -> subprocess.CompletedProcess[str]:
        if shutil.which("uv") is None:
            self.skipTest("uv is not available in PATH")

        tmp_path = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp_path, ignore_errors=True)
        env = os.environ.copy()
        env.update(
            {
                "DRY_RUN": "1",
                "SCRATCH": str(tmp_path / "scratch"),
                "UV_PROJECT_ENVIRONMENT": str(REPO_ROOT / ".venv"),
                "UV_CACHE_DIR": str(tmp_path / "uv-cache"),
                "XDG_CACHE_HOME": str(tmp_path / "xdg-cache"),
                "HF_HOME": str(tmp_path / "xdg-cache" / "huggingface"),
                "TORCH_HOME": str(tmp_path / "xdg-cache" / "torch"),
                "ART_DIR": str(tmp_path / "artifacts"),
                "GENERATED_CONFIG_DIR": str(tmp_path / "artifacts" / "generated_configs"),
                "SELECTED_VARIANTS_FILE": str(tmp_path / "artifacts" / "selected_variants.tsv"),
                "SUBMITTED_JOBS_FILE": str(tmp_path / "artifacts" / "submitted_jobs.tsv"),
                "LAUNCH_MANIFEST_PATH": str(tmp_path / "artifacts" / "launch_manifest.json"),
            }
        )
        env.update(extra_env)
        completed = subprocess.run(
            ["bash", str(LAUNCHER)],
            cwd=str(REPO_ROOT),
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        completed.tmp_path = tmp_path  # type: ignore[attr-defined]
        return completed

    def test_pairbench_launcher_dry_run_selects_requested_variant(self) -> None:
        completed = self._run_launcher(
            {
                "PHASE": "pairbench",
                "CHANNEL_NAMES_CSV": "wt_aliked_lg,kornia_disk_lg",
                "CONFIG_NAMES_CSV": "004-sal17-k300_b300-pairbench-wt-aliked-lg",
            }
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

        tmp_path = completed.tmp_path  # type: ignore[attr-defined]
        manifest = json.loads((tmp_path / "artifacts" / "launch_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["runner_kind_effective"], "pairbench")
        self.assertEqual(manifest["materialized_budget_branch"], "k300_b300")
        self.assertEqual(manifest["selected_variant_count"], 1)
        self.assertEqual(
            manifest["selected_variants"][0]["run_name"],
            "004-sal17-k300_b300-pairbench-wt-aliked-lg",
        )

        submitted = (tmp_path / "artifacts" / "submitted_jobs.tsv").read_text(encoding="utf-8")
        self.assertIn("dry-run\t004-sal17-k300_b300-pairbench-wt-aliked-lg\t", submitted)
        self.assertIn("run_pair_bench_config.sbatch", submitted)
        self.assertIn("DRY RUN: sbatch --export=ALL,CONFIG_PATH=", completed.stdout)

    def test_launcher_rejects_unknown_config_name(self) -> None:
        completed = self._run_launcher(
            {
                "PHASE": "ari_wt",
                "CHANNEL_NAMES_CSV": "wt_aliked_lg",
                "CONFIG_NAMES_CSV": "does-not-exist",
            }
        )
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("Unknown CONFIG_NAMES_CSV entries", completed.stderr)

    def test_finalist_fusion_launcher_allows_cross_val_runner(self) -> None:
        completed = self._run_launcher(
            {
                "PHASE": "finalist_fusion",
                "RUNNER_KIND": "cross_val",
                "CHANNEL_NAMES_CSV": "wt_aliked_lg,kornia_disk_lg",
                "CALIBRATION_METHODS_CSV": "none",
                "FUSION_METHODS_CSV": "equal_average",
                "CONFIG_NAMES_CSV": (
                    "004-sal17-k300_b300-finalist_fusion-"
                    "wt-aliked-lg--kornia-disk-lg-cal-none-fusion-equal-average"
                ),
            }
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

        tmp_path = completed.tmp_path  # type: ignore[attr-defined]
        manifest = json.loads((tmp_path / "artifacts" / "launch_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["runner_kind_effective"], "cross_val")
        self.assertTrue(manifest["runner_script"].endswith("run_cross_val_config.sbatch"))
        self.assertEqual(manifest["selected_variant_count"], 1)

        submitted = (tmp_path / "artifacts" / "submitted_jobs.tsv").read_text(encoding="utf-8")
        self.assertIn("run_cross_val_config.sbatch", submitted)


if __name__ == "__main__":
    unittest.main()
