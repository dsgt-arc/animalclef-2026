from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_wrapper(wrapper_path: Path, extra_env: dict[str, str]) -> subprocess.CompletedProcess[str]:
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
            "SAVE_DIR_ROOT": str(tmp_path / "artifacts" / "runs"),
        }
    )
    env.update(extra_env)
    completed = subprocess.run(
        ["bash", str(wrapper_path)],
        cwd=str(REPO_ROOT),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    completed.tmp_path = tmp_path  # type: ignore[attr-defined]
    return completed


class Sal17PhaseWrapperTests(unittest.TestCase):
    def tearDown(self) -> None:
        tmp_path = getattr(self, "_tmp_path", None)
        if tmp_path is not None:
            shutil.rmtree(tmp_path, ignore_errors=True)

    def _capture_tmp(self, completed: subprocess.CompletedProcess[str]) -> Path:
        tmp_path = completed.tmp_path  # type: ignore[attr-defined]
        self._tmp_path = tmp_path
        return tmp_path

    def test_pairbench_wrapper_sets_pairbench_phase(self) -> None:
        wrapper = REPO_ROOT / "experiments/05-local-matching/005-salamander-a0-pairbench-screen/submit_pairbench.sbatch"
        completed = _run_wrapper(
            wrapper,
            {
                "CHANNEL_NAMES_CSV": "wt_aliked_lg",
                "CONFIG_NAMES_CSV": "004-sal17-k300_b300-pairbench-wt-aliked-lg",
            },
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        tmp_path = self._capture_tmp(completed)
        manifest = json.loads((tmp_path / "artifacts" / "launch_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["phase"], "pairbench")
        self.assertEqual(manifest["runner_kind_effective"], "pairbench")
        self.assertEqual(manifest["selected_variant_count"], 1)

    def test_wildlife_wrapper_sets_ari_wt_phase(self) -> None:
        wrapper = REPO_ROOT / "experiments/06-calibration/001-salamander-a0-wildlife-calibration-ladder/submit_wildlife_calibration.sbatch"
        completed = _run_wrapper(
            wrapper,
            {
                "CHANNEL_NAMES_CSV": "wt_aliked_lg",
                "CALIBRATION_METHODS_CSV": "none",
                "CONFIG_NAMES_CSV": "004-sal17-k300_b300-ari_wt-wt-aliked-lg-cal-none",
            },
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        tmp_path = self._capture_tmp(completed)
        manifest = json.loads((tmp_path / "artifacts" / "launch_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["phase"], "ari_wt")
        self.assertEqual(manifest["runner_kind_effective"], "run")
        self.assertEqual(manifest["selected_variant_count"], 1)

    def test_kornia_wrapper_sets_ari_kornia_phase(self) -> None:
        wrapper = REPO_ROOT / "experiments/06-calibration/002-salamander-a0-kornia-calibration-ladder/submit_kornia_calibration.sbatch"
        completed = _run_wrapper(
            wrapper,
            {
                "CHANNEL_NAMES_CSV": "kornia_disk_lg",
                "CONFIG_NAMES_CSV": "004-sal17kraw-k300_b300-ari_kornia-kornia-disk-lg-cal-platt",
            },
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        tmp_path = self._capture_tmp(completed)
        manifest = json.loads((tmp_path / "artifacts" / "launch_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["phase"], "ari_kornia")
        self.assertEqual(manifest["runner_kind_effective"], "run")
        self.assertEqual(manifest["selected_variant_count"], 1)
        self.assertEqual(manifest["calibration_methods_csv"], "platt,isotonic")
        self.assertEqual(manifest["match_score_mode"], "matches")
        self.assertEqual(manifest["uncalibrated_local_normalization"], "none")

        cfg_path = (
            tmp_path
            / "artifacts"
            / "generated_configs"
            / "k300_b300"
            / "ari_kornia"
            / "004-sal17kraw-k300_b300-ari_kornia-kornia-disk-lg-cal-platt.yaml"
        )
        config_text = cfg_path.read_text(encoding="utf-8")
        self.assertIn("match_score_mode: matches", config_text)
        self.assertIn("uncalibrated_local_normalization: none", config_text)

    def test_fusion_wrapper_sets_finalist_fusion_phase(self) -> None:
        wrapper = REPO_ROOT / "experiments/07-fusion/001-salamander-a0-finalist-fusion/submit_finalist_fusion.sbatch"
        completed = _run_wrapper(
            wrapper,
            {
                "CHANNEL_NAMES_CSV": "wt_aliked_lg,kornia_disk_lg",
                "CALIBRATION_METHODS_CSV": "none",
                "FUSION_METHODS_CSV": "equal_average",
                "CONFIG_NAMES_CSV": (
                    "004-sal17-k300_b300-finalist_fusion-"
                    "wt-aliked-lg--kornia-disk-lg-cal-none-fusion-equal-average"
                ),
            },
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        tmp_path = self._capture_tmp(completed)
        manifest = json.loads((tmp_path / "artifacts" / "launch_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["phase"], "finalist_fusion")
        self.assertEqual(manifest["runner_kind_effective"], "run")
        self.assertEqual(manifest["selected_variant_count"], 1)

    def test_paper_faithful_wrapper_sets_raw_count_overrides(self) -> None:
        wrapper = (
            REPO_ROOT
            / "experiments/06-calibration/003-salamander-a0-wildlife-paper-faithful-ladder/submit_wildlife_paper_faithful.sbatch"
        )
        completed = _run_wrapper(
            wrapper,
            {
                "CHANNEL_NAMES_CSV": "wt_aliked_lg",
                "CALIBRATION_METHODS_CSV": "none",
                "CONFIG_NAMES_CSV": "004-sal17faithful-k300_b300-ari_wt-wt-aliked-lg-cal-none",
            },
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        tmp_path = self._capture_tmp(completed)
        manifest = json.loads((tmp_path / "artifacts" / "launch_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["phase"], "ari_wt")
        self.assertEqual(manifest["match_score_mode"], "matches")
        self.assertEqual(manifest["uncalibrated_local_normalization"], "none")

        cfg_path = (
            tmp_path
            / "artifacts"
            / "generated_configs"
            / "k300_b300"
            / "ari_wt"
            / "004-sal17faithful-k300_b300-ari_wt-wt-aliked-lg-cal-none.yaml"
        )
        config_text = cfg_path.read_text(encoding="utf-8")
        self.assertIn("match_score_mode: matches", config_text)
        self.assertIn("uncalibrated_local_normalization: none", config_text)


if __name__ == "__main__":
    unittest.main()
