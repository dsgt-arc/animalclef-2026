from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
WRAPPER = (
    REPO_ROOT
    / "experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision/submit_multichannel_route_decision.sbatch"
)


def _run_wrapper(extra_env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    if shutil.which("uv") is None:
        raise unittest.SkipTest("uv is not available in PATH")

    tmp_path = Path(tempfile.mkdtemp())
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
        ["bash", str(WRAPPER)],
        cwd=str(REPO_ROOT),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    completed.tmp_path = tmp_path  # type: ignore[attr-defined]
    return completed


class Sal21MultichannelRouteWrapperTests(unittest.TestCase):
    def tearDown(self) -> None:
        tmp_path = getattr(self, "_tmp_path", None)
        if tmp_path is not None:
            shutil.rmtree(tmp_path, ignore_errors=True)

    def _capture_tmp(self, completed: subprocess.CompletedProcess[str]) -> Path:
        tmp_path = completed.tmp_path  # type: ignore[attr-defined]
        self._tmp_path = tmp_path
        return tmp_path

    def test_ratio_route_defaults_to_core4_cross_val_matrix(self) -> None:
        completed = _run_wrapper({"SCORE_ROUTE": "ratio"})
        self.assertEqual(completed.returncode, 0, completed.stderr)
        tmp_path = self._capture_tmp(completed)
        manifest = json.loads((tmp_path / "artifacts" / "launch_manifest.json").read_text(encoding="utf-8"))

        self.assertEqual(manifest["phase"], "finalist_fusion")
        self.assertEqual(manifest["runner_kind_effective"], "cross_val")
        self.assertEqual(
            manifest["channel_names_csv"],
            "wt_aliked_lg,wt_disk_lg,wt_sift_lg,wt_superpoint_lg",
        )
        self.assertEqual(manifest["calibration_methods_csv"], "platt")
        self.assertEqual(manifest["fusion_methods_csv"], "equal_average,powell_linear")
        self.assertEqual(manifest["match_score_mode"], "")
        self.assertEqual(manifest["uncalibrated_local_normalization"], "")
        self.assertEqual(manifest["selected_variant_count"], 2)

        cfg_dir = tmp_path / "artifacts" / "generated_configs" / "k300_b300" / "finalist_fusion"
        equal_cfg = (
            cfg_dir
            / "002-sal21ratio-k300_b300-finalist_fusion-wt-aliked-lg--wt-disk-lg--wt-sift-lg--wt-superpoint-lg-cal-platt-fusion-equal-average.yaml"
        )
        config_text = equal_cfg.read_text(encoding="utf-8")
        self.assertIn("match_score_mode: match_ratio", config_text)
        self.assertIn("uncalibrated_local_normalization: rank", config_text)
        self.assertIn("method: agglo", config_text)
        self.assertIn("- wt_superpoint_lg", config_text)

    def test_raw_route_sets_raw_overrides(self) -> None:
        completed = _run_wrapper({"SCORE_ROUTE": "raw"})
        self.assertEqual(completed.returncode, 0, completed.stderr)
        tmp_path = self._capture_tmp(completed)
        manifest = json.loads((tmp_path / "artifacts" / "launch_manifest.json").read_text(encoding="utf-8"))

        self.assertEqual(manifest["match_score_mode"], "matches")
        self.assertEqual(manifest["uncalibrated_local_normalization"], "none")
        self.assertEqual(manifest["selected_variant_count"], 2)

        cfg_dir = tmp_path / "artifacts" / "generated_configs" / "k300_b300" / "finalist_fusion"
        equal_cfg = (
            cfg_dir
            / "002-sal21raw-k300_b300-finalist_fusion-wt-aliked-lg--wt-disk-lg--wt-sift-lg--wt-superpoint-lg-cal-platt-fusion-equal-average.yaml"
        )
        config_text = equal_cfg.read_text(encoding="utf-8")
        self.assertIn("match_score_mode: matches", config_text)
        self.assertIn("uncalibrated_local_normalization: none", config_text)
        self.assertIn("- wt_superpoint_lg", config_text)


if __name__ == "__main__":
    unittest.main()
