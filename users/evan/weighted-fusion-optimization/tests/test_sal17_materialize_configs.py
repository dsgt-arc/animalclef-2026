from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_DIR = (
    REPO_ROOT
    / "experiments/05-local-matching/004-salamander-a0-wildfusion-ladder"
)
MATERIALIZE_SCRIPT = EXPERIMENT_DIR / "scripts/materialize_wildfusion_ladder_configs.py"


def _run(args: list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *args],
        cwd=str(cwd or REPO_ROOT),
        text=True,
        capture_output=True,
        check=False,
    )


class Sal17MaterializeTests(unittest.TestCase):
    def test_materialize_defaults_to_selected_k300_branch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_dir = Path(tmp_dir) / "generated"
            completed = _run(
                [
                    str(MATERIALIZE_SCRIPT),
                    "--output-dir",
                    str(output_dir),
                    "--phase",
                    "ari_kornia",
                    "--channel-names-csv",
                    "kornia_disk_lg",
                    "--calibration-methods-csv",
                    "none",
                ]
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)

            manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["budget_branch_requested"], "selected")
            self.assertEqual(manifest["budget_branch"], "k300_b300")

            cfg = yaml.safe_load(
                (
                    output_dir
                    / "k300_b300"
                    / "ari_kornia"
                    / "004-sal17-k300_b300-ari_kornia-kornia-disk-lg-cal-none.yaml"
                ).read_text(encoding="utf-8")
            )
            self.assertEqual(cfg["retrieval"]["k"], 300)
            self.assertEqual(cfg["retrieval"]["b"], 300)
            self.assertEqual(cfg["local"]["kornia_channels"], ["kornia_disk_lg"])

    def test_materialize_pairbench_supports_kornia_disk_lg(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_dir = Path(tmp_dir) / "generated"
            completed = _run(
                [
                    str(MATERIALIZE_SCRIPT),
                    "--output-dir",
                    str(output_dir),
                    "--budget-branch",
                    "k050_b050",
                    "--phase",
                    "pairbench",
                    "--channel-names-csv",
                    "wt_aliked_lg,kornia_disk_lg",
                ]
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)

            manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(len(manifest["variants"]), 2)

            wt_cfg = yaml.safe_load(
                (
                    output_dir
                    / "k050_b050"
                    / "pairbench"
                    / "004-sal17-k050_b050-pairbench-wt-aliked-lg.yaml"
                ).read_text(encoding="utf-8")
            )
            self.assertEqual(wt_cfg["retrieval"]["k"], 50)
            self.assertEqual(wt_cfg["retrieval"]["b"], 50)
            self.assertEqual(wt_cfg["local"]["wildlife_tools_channels"], ["wt_aliked_lg"])
            self.assertEqual(wt_cfg["local"]["kornia_channels"], [])

            kornia_cfg = yaml.safe_load(
                (
                    output_dir
                    / "k050_b050"
                    / "pairbench"
                    / "004-sal17-k050_b050-pairbench-kornia-disk-lg.yaml"
                ).read_text(encoding="utf-8")
            )
            self.assertEqual(kornia_cfg["local"]["wildlife_tools_channels"], [])
            self.assertEqual(kornia_cfg["local"]["kornia_channels"], ["kornia_disk_lg"])

    def test_materialize_finalist_fusion_forces_agglo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_dir = Path(tmp_dir) / "generated"
            completed = _run(
                [
                    str(MATERIALIZE_SCRIPT),
                    "--output-dir",
                    str(output_dir),
                    "--budget-branch",
                    "k300_b300",
                    "--phase",
                    "finalist_fusion",
                    "--channel-names-csv",
                    "wt_aliked_lg,kornia_disk_lg",
                    "--calibration-methods-csv",
                    "none,platt",
                    "--fusion-methods-csv",
                    "equal_average,powell_linear",
                ]
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)

            manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(len(manifest["variants"]), 4)

            powell_cfg = yaml.safe_load(
                (
                    output_dir
                    / "k300_b300"
                    / "finalist_fusion"
                    / "004-sal17-k300_b300-finalist_fusion-wt-aliked-lg--kornia-disk-lg-cal-platt-fusion-powell-linear.yaml"
                ).read_text(encoding="utf-8")
            )
            self.assertEqual(powell_cfg["clustering"]["method"], "agglo")
            self.assertEqual(
                powell_cfg["local"]["wildlife_tools_channels"],
                ["wt_aliked_lg"],
            )
            self.assertEqual(
                powell_cfg["local"]["kornia_channels"],
                ["kornia_disk_lg"],
            )

    def test_materialize_finalist_fusion_rejects_single_channel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_dir = Path(tmp_dir) / "generated"
            completed = _run(
                [
                    str(MATERIALIZE_SCRIPT),
                    "--output-dir",
                    str(output_dir),
                    "--budget-branch",
                    "k050_b050",
                    "--phase",
                    "finalist_fusion",
                    "--channel-names-csv",
                    "wt_aliked_lg",
                ]
            )
            self.assertNotEqual(completed.returncode, 0)
            self.assertIn("requires at least two channels", completed.stderr)

    def test_materialize_ari_wt_defaults_include_superpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_dir = Path(tmp_dir) / "generated"
            completed = _run(
                [
                    str(MATERIALIZE_SCRIPT),
                    "--output-dir",
                    str(output_dir),
                    "--phase",
                    "ari_wt",
                    "--calibration-methods-csv",
                    "none",
                ]
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)

            manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
            run_names = {variant["run_name"] for variant in manifest["variants"]}
            self.assertEqual(len(run_names), 5)
            self.assertIn("004-sal17-k300_b300-ari_wt-wt-superpoint-lg-cal-none", run_names)

    def test_materialize_supports_score_mode_and_normalization_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_dir = Path(tmp_dir) / "generated"
            completed = _run(
                [
                    str(MATERIALIZE_SCRIPT),
                    "--output-dir",
                    str(output_dir),
                    "--phase",
                    "ari_wt",
                    "--channel-names-csv",
                    "wt_aliked_lg",
                    "--calibration-methods-csv",
                    "none",
                    "--match-score-mode",
                    "matches",
                    "--uncalibrated-local-normalization",
                    "none",
                    "--experiment-prefix",
                    "004-sal17faithful",
                ]
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)

            manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["match_score_mode"], "matches")
            self.assertEqual(manifest["uncalibrated_local_normalization"], "none")

            cfg = yaml.safe_load(
                (
                    output_dir
                    / "k300_b300"
                    / "ari_wt"
                    / "004-sal17faithful-k300_b300-ari_wt-wt-aliked-lg-cal-none.yaml"
                ).read_text(encoding="utf-8")
            )
            self.assertEqual(cfg["local"]["match_score_mode"], "matches")
            self.assertEqual(cfg["fusion"]["uncalibrated_local_normalization"], "none")


if __name__ == "__main__":
    unittest.main()
