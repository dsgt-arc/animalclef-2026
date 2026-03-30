from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from animalclef_pipeline.config import PipelineConfig
from animalclef_pipeline.run_dataset import DatasetRunResult
from animalclef_pipeline.run_experiment import run_pipeline
from animalclef_pipeline.runtime_status import ExperimentStatusWriter


def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


class RuntimeStatusWriterTests(unittest.TestCase):
    def test_review_bundle_includes_parent_logs_and_partial_signal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_dir = Path(tmp_dir) / "artifacts" / "run-a"
            run_dir.mkdir(parents=True)
            summary_path = run_dir / "summary.json"
            submission_path = run_dir / "submission.csv"
            registry_path = run_dir.parent / "experiment_registry.jsonl"
            (run_dir.parent / "slurm-123.out").write_text("log\n", encoding="utf-8")
            (run_dir.parent / "run-123.log").write_text("pipeline log\n", encoding="utf-8")
            summary_path.write_text("{}\n", encoding="utf-8")
            submission_path.write_text("image_id,cluster\n", encoding="utf-8")
            registry_path.write_text("{}\n", encoding="utf-8")

            writer = ExperimentStatusWriter(
                output_dir=run_dir,
                experiment_name="unit-test-exp",
                config_path="experiments/test/config.yaml",
            )
            writer.write_started(planned_datasets=["DatasetA"], datasets_total=1)
            writer.write_progress(
                phase="dataset",
                current_dataset="DatasetA",
                dataset_stage="completed",
                datasets_completed=1,
                datasets_total=1,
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
                partial_submission=True,
            )
            writer.write_review_bundle(
                state="succeeded",
                selected_datasets=["DatasetA"],
                summary_path=summary_path,
                submission_path=submission_path,
                registry_path=registry_path,
                partial_submission=True,
            )

            final_payload = _read_json(writer.final_path)
            bundle_payload = _read_json(writer.review_bundle_path)

        self.assertEqual(final_payload["state"], "succeeded")
        self.assertTrue(bundle_payload["review_ready"])
        self.assertTrue(bundle_payload["partial_submission"])
        self.assertIn("partial_submission", bundle_payload["suspicious_signals"])
        self.assertIn(str(run_dir.parent / "slurm-123.out"), bundle_payload["log_paths"])
        self.assertIn(str(run_dir.parent / "run-123.log"), bundle_payload["log_paths"])

    def test_review_bundle_can_skip_submission_requirement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_dir = Path(tmp_dir) / "artifacts" / "sweep-job"
            run_dir.mkdir(parents=True)
            summary_path = run_dir / "job_manifest.json"
            registry_path = run_dir / "experiment_registry.jsonl"
            summary_path.write_text("{}\n", encoding="utf-8")
            registry_path.write_text("{}\n", encoding="utf-8")

            writer = ExperimentStatusWriter(
                output_dir=run_dir,
                experiment_name="unit-test-sweep",
            )
            writer.write_review_bundle(
                state="succeeded",
                summary_path=summary_path,
                registry_path=registry_path,
                expect_submission=False,
            )
            bundle_payload = _read_json(writer.review_bundle_path)

        self.assertTrue(bundle_payload["review_ready"])
        self.assertEqual(bundle_payload["expected_artifacts"]["submission"], False)
        self.assertNotIn("missing_submission", bundle_payload["suspicious_signals"])


class RunPipelineStatusIntegrationTests(unittest.TestCase):
    def test_run_pipeline_writes_status_files_on_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir) / "artifacts"
            cfg = PipelineConfig()
            cfg.experiment.name = "status-success"
            cfg.logging.save_dir = str(out_dir)
            cfg.local.skip_matching = True
            cfg.runtime.device = "cpu"

            bundles = [
                SimpleNamespace(name="DatasetA"),
                SimpleNamespace(name="DatasetB"),
            ]
            meta = pd.DataFrame({"dataset": ["DatasetA", "DatasetB"]})
            sample = pd.DataFrame({"image_id": ["a1", "a2", "b1"]})
            dataset_root = SimpleNamespace(root=str(Path(tmp_dir) / "dataset-root"))

            def fake_run_dataset_bundle(**kwargs):
                bundle = kwargs["bundle"]
                if bundle.name == "DatasetA":
                    frame = pd.DataFrame(
                        {
                            "image_id": ["a1", "a2"],
                            "cluster": ["cluster_a_0", "cluster_a_1"],
                        }
                    )
                    ari = 0.11
                else:
                    frame = pd.DataFrame(
                        {
                            "image_id": ["b1"],
                            "cluster": ["cluster_b_0"],
                        }
                    )
                    ari = 0.22
                return DatasetRunResult(
                    dataset_name=bundle.name,
                    prediction_frame=frame,
                    diagnostics={"val": {"ari_selected": ari}},
                )

            with patch("animalclef_pipeline.run_experiment.load_competition_metadata", return_value=(dataset_root, meta, sample)), patch(
                "animalclef_pipeline.run_experiment.list_dataset_bundles",
                return_value=bundles,
            ), patch(
                "animalclef_pipeline.run_experiment.build_global_pipelines",
                return_value=[],
            ), patch(
                "animalclef_pipeline.run_experiment.run_dataset_bundle",
                side_effect=fake_run_dataset_bundle,
            ):
                submission_path = run_pipeline(cfg, config_path="experiments/test/config.yaml")

            status_dir = out_dir / "_status"
            final_payload = _read_json(status_dir / "final.json")
            bundle_payload = _read_json(status_dir / "review_bundle.json")
            summary_payload = _read_json(out_dir / "summary.json")
            submission_exists = Path(submission_path).exists()

        self.assertTrue(submission_exists)
        self.assertEqual(final_payload["state"], "succeeded")
        self.assertEqual(final_payload["datasets_completed"], 2)
        self.assertEqual(final_payload["datasets_total"], 2)
        self.assertTrue(bundle_payload["review_ready"])
        self.assertEqual(sorted(bundle_payload["selected_datasets"]), ["DatasetA", "DatasetB"])
        self.assertEqual(sorted(summary_payload.keys()), ["DatasetA", "DatasetB"])

    def test_run_pipeline_writes_failure_status_and_bundle_on_exception(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir) / "artifacts"
            cfg = PipelineConfig()
            cfg.experiment.name = "status-failure"
            cfg.logging.save_dir = str(out_dir)
            cfg.local.skip_matching = True
            cfg.runtime.device = "cpu"

            bundles = [
                SimpleNamespace(name="DatasetA"),
                SimpleNamespace(name="DatasetB"),
            ]
            meta = pd.DataFrame({"dataset": ["DatasetA", "DatasetB"]})
            sample = pd.DataFrame({"image_id": ["a1", "b1"]})
            dataset_root = SimpleNamespace(root=str(Path(tmp_dir) / "dataset-root"))

            def fake_run_dataset_bundle(**kwargs):
                bundle = kwargs["bundle"]
                if bundle.name == "DatasetA":
                    return DatasetRunResult(
                        dataset_name="DatasetA",
                        prediction_frame=pd.DataFrame(
                            {"image_id": ["a1"], "cluster": ["cluster_a_0"]}
                        ),
                        diagnostics={"val": {"ari_selected": 0.11}},
                    )
                raise RuntimeError("boom")

            with patch("animalclef_pipeline.run_experiment.load_competition_metadata", return_value=(dataset_root, meta, sample)), patch(
                "animalclef_pipeline.run_experiment.list_dataset_bundles",
                return_value=bundles,
            ), patch(
                "animalclef_pipeline.run_experiment.build_global_pipelines",
                return_value=[],
            ), patch(
                "animalclef_pipeline.run_experiment.run_dataset_bundle",
                side_effect=fake_run_dataset_bundle,
            ):
                with self.assertRaisesRegex(RuntimeError, "boom"):
                    run_pipeline(cfg, config_path="experiments/test/config.yaml")

            status_dir = out_dir / "_status"
            final_payload = _read_json(status_dir / "final.json")
            bundle_payload = _read_json(status_dir / "review_bundle.json")

        self.assertEqual(final_payload["state"], "failed")
        self.assertEqual(final_payload["error"]["type"], "RuntimeError")
        self.assertEqual(final_payload["current_dataset"], "DatasetB")
        self.assertFalse(bundle_payload["review_ready"])
        self.assertIn("final_state:failed", bundle_payload["suspicious_signals"])
        self.assertIn("missing_submission", bundle_payload["suspicious_signals"])


if __name__ == "__main__":
    unittest.main()
