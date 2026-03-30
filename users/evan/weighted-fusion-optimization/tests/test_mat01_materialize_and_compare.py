from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_DIR = (
    REPO_ROOT
    / "experiments/05-local-matching/002-cross-species-pair-benchmark-bakeoff"
)
MATERIALIZE_SCRIPT = EXPERIMENT_DIR / "scripts/materialize_pair_benchmark_configs.py"
COMPARE_SCRIPT = EXPERIMENT_DIR / "scripts/compare_pair_benchmark_variants.py"


def _run(args: list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *args],
        cwd=str(cwd or REPO_ROOT),
        text=True,
        capture_output=True,
        check=False,
    )


def _write_variant_run(
    root: Path,
    *,
    dataset: str,
    variant_name: str,
    local_metric_key: str,
    pr_auc: float,
    pairs: np.ndarray,
    labels: np.ndarray,
) -> Path:
    run_dir = root / variant_name
    dataset_dir = run_dir / dataset
    dataset_dir.mkdir(parents=True, exist_ok=True)

    global_metrics = {
        "n_pairs": int(len(labels)),
        "n_finite_scores": int(len(labels)),
        "finite_score_rate": 1.0,
        "roc_auc": 0.62,
        "pr_auc": 0.58,
        "score_mean_pos": 0.70,
        "score_mean_neg": 0.25,
    }
    local_metrics = {
        "n_pairs": int(len(labels)),
        "n_finite_scores": int(len(labels)),
        "finite_score_rate": 1.0,
        "roc_auc": min(0.9999, pr_auc + 0.05),
        "pr_auc": pr_auc,
        "matcher_runtime_seconds": 2.0 + pr_auc,
        "matcher_runtime_seconds_per_pair": (2.0 + pr_auc) / max(1, len(labels)),
        "score_mean_pos": 0.80,
        "score_mean_neg": 0.20,
    }

    summary = {
        dataset: {
            "n_images": 6,
            "n_identities": 3,
            "n_pairs": int(len(labels)),
            "matchers": ["global", local_metric_key],
            "local_runtime_reporting": "exact_single_channel_only",
            "pair_meta": {
                "n_pairs": int(len(labels)),
                "n_pos_pairs": int(np.sum(labels == 1)),
                "n_neg_pairs": int(np.sum(labels == 0)),
            },
            "retrieval": {
                "k": 50,
                "b_local": 50,
                "mutual_knn": True,
                "rerank": {},
            },
        }
    }
    (run_dir / "pair_benchmark_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    (dataset_dir / "pair_benchmark_metrics.json").write_text(
        json.dumps({"global": global_metrics, local_metric_key: local_metrics}, indent=2) + "\n",
        encoding="utf-8",
    )
    np.savez_compressed(
        dataset_dir / "pair_benchmark.npz",
        pair_i=pairs[:, 0].astype(np.int32),
        pair_j=pairs[:, 1].astype(np.int32),
        pair_label=labels.astype(np.int8),
        metadata_json=np.asarray(json.dumps({"n_pairs": int(len(labels))})),
    )
    return run_dir


class Mat01MaterializeTests(unittest.TestCase):
    def test_materialize_generates_expected_single_channel_configs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_dir = Path(tmp_dir) / "generated"
            completed = _run(
                [
                    str(MATERIALIZE_SCRIPT),
                    "--output-dir",
                    str(output_dir),
                    "--species-csv",
                    "LynxID2025,SeaTurtleID2022",
                    "--stages-csv",
                    "fast",
                    "--channel-names-csv",
                    "wt_aliked_lg,kornia_disk_adalam",
                ]
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)

            manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(len(manifest["variants"]), 4)

            lynx_cfg = yaml.safe_load(
                (output_dir / "lynxid2025" / "fast" / "wt_aliked_lg.yaml").read_text(encoding="utf-8")
            )
            self.assertEqual(lynx_cfg["data"]["datasets"], ["LynxID2025"])
            self.assertFalse(lynx_cfg["local"]["skip_matching"])
            self.assertEqual(lynx_cfg["local"]["wildlife_tools_channels"], ["wt_aliked_lg"])
            self.assertEqual(lynx_cfg["local"]["kornia_channels"], [])
            self.assertFalse(lynx_cfg["local"]["enable_loftr"])

            turtle_cfg = yaml.safe_load(
                (output_dir / "seaturtleid2022" / "fast" / "kornia_disk_adalam.yaml").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(turtle_cfg["data"]["datasets"], ["SeaTurtleID2022"])
            self.assertEqual(turtle_cfg["local"]["wildlife_tools_channels"], [])
            self.assertEqual(turtle_cfg["local"]["kornia_channels"], ["kornia_disk_adalam"])
            self.assertFalse(turtle_cfg["local"]["enable_loftr"])

    def test_materialize_rejects_stage_channel_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_dir = Path(tmp_dir) / "generated"
            completed = _run(
                [
                    str(MATERIALIZE_SCRIPT),
                    "--output-dir",
                    str(output_dir),
                    "--species-csv",
                    "LynxID2025",
                    "--stages-csv",
                    "fast",
                    "--channel-names-csv",
                    "wt_loftr",
                ]
            )
            self.assertNotEqual(completed.returncode, 0)
            self.assertIn("not compatible with stages", completed.stderr)


class Mat01CompareTests(unittest.TestCase):
    def test_compare_ranks_variants_and_writes_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            dataset = "LynxID2025"
            pairs = np.asarray([[0, 1], [0, 2], [3, 4], [4, 5]], dtype=np.int32)
            labels = np.asarray([1, 0, 1, 0], dtype=np.int8)

            aliked_dir = _write_variant_run(
                tmp_path,
                dataset=dataset,
                variant_name="wt_aliked_lg",
                local_metric_key="wt_aliked_lg_count_0.3",
                pr_auc=0.81,
                pairs=pairs,
                labels=labels,
            )
            disk_dir = _write_variant_run(
                tmp_path,
                dataset=dataset,
                variant_name="wt_disk_lg",
                local_metric_key="wt_disk_lg_count_0.3",
                pr_auc=0.77,
                pairs=pairs,
                labels=labels,
            )

            output_json = tmp_path / "comparison.json"
            output_md = tmp_path / "comparison.md"
            completed = _run(
                [
                    str(COMPARE_SCRIPT),
                    "--dataset",
                    dataset,
                    "--variant",
                    f"wt_aliked_lg={aliked_dir}",
                    "--variant",
                    f"wt_disk_lg={disk_dir}",
                    "--output-json",
                    str(output_json),
                    "--output-md",
                    str(output_md),
                ]
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            report = json.loads(output_json.read_text(encoding="utf-8"))
            self.assertEqual(report["promotion_shortlist"]["top_k_by_pr_auc"][0], "wt_aliked_lg")
            self.assertEqual(report["n_variants"], 2)
            self.assertTrue(output_md.exists())

    def test_compare_rejects_mismatched_pair_sets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            dataset = "SeaTurtleID2022"
            pairs = np.asarray([[0, 1], [2, 3], [3, 4]], dtype=np.int32)
            labels = np.asarray([1, 0, 0], dtype=np.int8)
            bad_pairs = np.asarray([[0, 1], [1, 2], [3, 4]], dtype=np.int32)

            aliked_dir = _write_variant_run(
                tmp_path,
                dataset=dataset,
                variant_name="wt_aliked_lg",
                local_metric_key="wt_aliked_lg_count_0.3",
                pr_auc=0.70,
                pairs=pairs,
                labels=labels,
            )
            disk_dir = _write_variant_run(
                tmp_path,
                dataset=dataset,
                variant_name="wt_disk_lg",
                local_metric_key="wt_disk_lg_count_0.3",
                pr_auc=0.69,
                pairs=bad_pairs,
                labels=labels,
            )

            completed = _run(
                [
                    str(COMPARE_SCRIPT),
                    "--dataset",
                    dataset,
                    "--variant",
                    f"wt_aliked_lg={aliked_dir}",
                    "--variant",
                    f"wt_disk_lg={disk_dir}",
                ]
            )
            self.assertNotEqual(completed.returncode, 0)
            self.assertIn("pair indices differ", completed.stderr.lower())


if __name__ == "__main__":
    unittest.main()
