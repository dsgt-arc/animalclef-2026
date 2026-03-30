from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_DIR = REPO_ROOT / "experiments/06-calibration/005-salamander-a0-kornia-tuning-ladder"
SCRIPT_PATH = EXPERIMENT_DIR / "scripts/materialize_kornia_tuning_ladder.py"


class SalamanderKorniaTuningMaterializerTests(unittest.TestCase):
    def _run_materializer(self, *extra_args: str) -> dict:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir) / "generated"
            cmd = [
                sys.executable,
                str(SCRIPT_PATH),
                "--experiment-dir",
                str(EXPERIMENT_DIR),
                "--output-dir",
                str(output_dir),
                *extra_args,
            ]
            completed = subprocess.run(cmd, check=True, capture_output=True, text=True)
            self.assertIn('"variants"', completed.stdout)
            manifest_path = output_dir / "manifest.json"
            self.assertTrue(manifest_path.exists())
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for variant in manifest["variants"]:
                config_path = Path(variant["config_path"])
                self.assertTrue(config_path.exists())
                variant["config"] = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            return manifest

    def test_disk_lg_budget_defaults_generate_nine_variants(self) -> None:
        manifest = self._run_materializer("--phase", "disk_lg_budget")
        self.assertEqual(len(manifest["variants"]), 9)
        run_names = {variant["run_name"] for variant in manifest["variants"]}
        self.assertIn("005-sal24-disk-lg-budget-kp1024-r320-cal-platt", run_names)
        self.assertIn("005-sal24-disk-lg-budget-kp2048-r384-cal-platt", run_names)
        for variant in manifest["variants"]:
            cfg = variant["config"]
            self.assertEqual(cfg["local"]["kornia_channels"], ["kornia_disk_lg"])
            self.assertEqual(cfg["local"]["wildlife_tools_channels"], [])
            self.assertEqual(cfg["calibration"]["method"], "platt")
            self.assertEqual(cfg["retrieval"]["b"], 300)
            self.assertFalse(cfg["local"]["gating"]["enabled"])

    def test_disk_lg_pair_volume_defaults_generate_six_variants(self) -> None:
        manifest = self._run_materializer("--phase", "disk_lg_pair_volume")
        self.assertEqual(len(manifest["variants"]), 6)
        variant_ids = {variant["variant_id"] for variant in manifest["variants"]}
        self.assertEqual(
            variant_ids,
            {
                "b200_gating_off",
                "b200_gating_on",
                "b250_gating_off",
                "b250_gating_on",
                "b300_gating_off",
                "b300_gating_on",
            },
        )
        configs_by_id = {variant["variant_id"]: variant["config"] for variant in manifest["variants"]}
        self.assertEqual(configs_by_id["b200_gating_off"]["retrieval"]["b"], 200)
        self.assertFalse(configs_by_id["b200_gating_off"]["local"]["gating"]["enabled"])
        self.assertTrue(configs_by_id["b200_gating_on"]["local"]["gating"]["enabled"])
        self.assertEqual(configs_by_id["b200_gating_on"]["local"]["kornia_max_kp"], 2048)
        self.assertEqual(configs_by_id["b200_gating_on"]["local"]["local_resize_long_edge"], 384)

    def test_disk_smnn_budget_uses_smnn_channel(self) -> None:
        manifest = self._run_materializer(
            "--phase",
            "disk_smnn_budget",
            "--kornia-max-kp-csv",
            "1024",
            "--local-resize-long-edge-csv",
            "320,384",
        )
        self.assertEqual(len(manifest["variants"]), 2)
        for variant in manifest["variants"]:
            cfg = variant["config"]
            self.assertEqual(cfg["local"]["kornia_channels"], ["kornia_disk_smnn"])


if __name__ == "__main__":
    unittest.main()
