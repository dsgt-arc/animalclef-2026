from __future__ import annotations

import unittest

import numpy as np

from animalclef_pipeline.stages.cluster_stage import FittedClusteringModel
from animalclef_pipeline.stages.evaluate_stage import compute_validation_metrics
from animalclef_pipeline.stages.fuse_stage import FittedFusionModel


class ValidationMetricReportingTests(unittest.TestCase):
    def test_backend_ari_reports_held_out_score_not_fit_split_tuning_score(self) -> None:
        clustering_model = FittedClusteringModel(
            backend="components",
            params={"threshold": 0.90},
            tuning_score=0.125,
        )
        fusion_model = FittedFusionModel(
            method="linear",
            alpha=0.5,
            optimizer="powell",
            objective_score=0.25,
        )

        out = compute_validation_metrics(
            y_true_int=np.array([0, 0, 1, 1], dtype=np.int32),
            y_pred=np.array([0, 0, 1, 2], dtype=np.int32),
            clustering_model=clustering_model,
            fusion_model=fusion_model,
            nested_info={"enabled": True, "applied": True, "fit_size": 10, "eval_size": 4, "reason": "ok"},
        )

        self.assertAlmostEqual(float(out["ari_selected"]), float(out["ari_components"]), places=8)
        self.assertAlmostEqual(float(out["clustering_tuning_score"]), 0.125, places=8)
        self.assertAlmostEqual(float(out["ari_components_tuning_score"]), 0.125, places=8)
        self.assertNotAlmostEqual(float(out["ari_selected"]), 0.125, places=6)

    def test_agglo_preserves_legacy_powell_objective_field(self) -> None:
        clustering_model = FittedClusteringModel(
            backend="agglo",
            params={"threshold": 0.30},
            tuning_score=0.40,
        )
        fusion_model = FittedFusionModel(
            method="linear",
            alpha=0.5,
            optimizer="powell",
            objective_score=0.55,
        )

        out = compute_validation_metrics(
            y_true_int=np.array([0, 0, 1], dtype=np.int32),
            y_pred=np.array([0, 0, 1], dtype=np.int32),
            clustering_model=clustering_model,
            fusion_model=fusion_model,
            nested_info={"enabled": False, "applied": False, "fit_size": 3, "eval_size": 3, "reason": "disabled"},
        )

        self.assertAlmostEqual(float(out["ari_agglo"]), 1.0, places=8)
        self.assertAlmostEqual(float(out["clustering_tuning_score"]), 0.40, places=8)
        self.assertAlmostEqual(float(out["ari_agglo_tuning_score"]), 0.40, places=8)
        self.assertAlmostEqual(float(out["ari_agglo_tuned"]), 0.55, places=8)


if __name__ == "__main__":
    unittest.main()
