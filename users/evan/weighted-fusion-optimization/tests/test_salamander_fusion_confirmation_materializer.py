from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_DIR = REPO_ROOT / "experiments/07-fusion/004-salamander-a0-fusion-confirmation-matrix"
SCRIPT_PATH = EXPERIMENT_DIR / "scripts/materialize_confirmation_matrix.py"


class SalamanderFusionConfirmationMaterializerTests(unittest.TestCase):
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

    def test_optimizer_backend_defaults_generate_six_variants(self) -> None:
        manifest = self._run_materializer("--phase", "optimizer_backend")
        self.assertEqual(len(manifest["variants"]), 6)
        run_names = {variant["run_name"] for variant in manifest["variants"]}
        self.assertIn(
            "004-sal23-optimizer_backend-core4-cal-platt-backend-agglo-linear-powell",
            run_names,
        )
        self.assertIn(
            "004-sal23-optimizer_backend-core4-cal-platt-backend-components-linear-differential-evolution",
            run_names,
        )
        for variant in manifest["variants"]:
            cfg = variant["config"]
            self.assertEqual(cfg["fusion"]["method"], "linear")
            self.assertIn(cfg["fusion"]["optimizer"], {"powell", "random_dirichlet", "differential_evolution"})
            self.assertIn(cfg["clustering"]["method"], {"agglo", "components"})
            self.assertEqual(cfg["local"]["wildlife_tools_channels"], ["wt_aliked_lg", "wt_disk_lg", "wt_sift_lg", "wt_superpoint_lg"])
            self.assertEqual(cfg["local"]["kornia_channels"], [])

    def test_wildlife_subset_phase_uses_anchor_route(self) -> None:
        manifest = self._run_materializer(
            "--phase",
            "wildlife_subset",
            "--anchor-backend",
            "components",
            "--anchor-linear-optimizer",
            "differential_evolution",
        )
        self.assertEqual(len(manifest["variants"]), 5)
        variant_ids = {variant["variant_id"] for variant in manifest["variants"]}
        self.assertEqual(variant_ids, {"core2", "core3_sift", "core3_superpoint", "core4", "core5_loftr"})
        for variant in manifest["variants"]:
            cfg = variant["config"]
            self.assertEqual(cfg["clustering"]["method"], "components")
            self.assertEqual(cfg["fusion"]["method"], "linear")
            self.assertEqual(cfg["fusion"]["optimizer"], "differential_evolution")

    def test_kornia_addon_phase_generates_anchor_and_two_singles(self) -> None:
        manifest = self._run_materializer("--phase", "kornia_addon")
        self.assertEqual(len(manifest["variants"]), 3)
        variant_ids = {variant["variant_id"] for variant in manifest["variants"]}
        self.assertEqual(
            variant_ids,
            {"wildlife_anchor", "plus_kornia_disk_smnn", "plus_kornia_disk_lg"},
        )
        configs_by_id = {variant["variant_id"]: variant["config"] for variant in manifest["variants"]}
        self.assertEqual(configs_by_id["wildlife_anchor"]["local"]["kornia_channels"], [])
        self.assertEqual(configs_by_id["plus_kornia_disk_smnn"]["local"]["kornia_channels"], ["kornia_disk_smnn"])
        self.assertEqual(configs_by_id["plus_kornia_disk_lg"]["local"]["kornia_channels"], ["kornia_disk_lg"])

    def test_mixed_finalist_defaults_include_linear_and_logistic(self) -> None:
        manifest = self._run_materializer("--phase", "mixed_finalist")
        self.assertEqual(len(manifest["variants"]), 8)
        fusion_methods = {variant["fusion_method"] for variant in manifest["variants"]}
        self.assertEqual(fusion_methods, {"linear", "logistic"})
        for variant in manifest["variants"]:
            cfg = variant["config"]
            if variant["fusion_method"] == "linear":
                self.assertEqual(cfg["fusion"]["optimizer"], "powell")
            else:
                self.assertIsNone(cfg["fusion"]["optimizer"])

    def test_all_channel_stress_can_generate_linear_and_equal_average(self) -> None:
        manifest = self._run_materializer(
            "--phase",
            "all_channel_stress",
            "--fusion-methods-csv",
            "linear,equal_average",
        )
        self.assertEqual(len(manifest["variants"]), 4)
        variant_ids = {variant["variant_id"] for variant in manifest["variants"]}
        self.assertEqual(variant_ids, {"wildlife_anchor", "all_channels"})
        all_channel_configs = [
            variant["config"]
            for variant in manifest["variants"]
            if variant["variant_id"] == "all_channels"
        ]
        self.assertEqual(len(all_channel_configs), 2)
        for cfg in all_channel_configs:
            self.assertEqual(len(cfg["local"]["wildlife_tools_channels"]), 5)
            self.assertEqual(len(cfg["local"]["kornia_channels"]), 5)


if __name__ == "__main__":
    unittest.main()
