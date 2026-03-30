from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from animalclef_pipeline.config import PipelineConfig, load_config
from animalclef_pipeline.fusion.logistic import LogisticEdgeModel, predict_logistic_matrix
from animalclef_pipeline.fusion.weighted_sum import (
    optimize_linear_fusion,
)
from animalclef_pipeline.fusion.xgboost import XGBoostEdgeModel, predict_xgboost_matrix


def _toy_linear_inputs() -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    global_sim = np.zeros((3, 3), dtype=np.float32)
    good = np.array(
        [
            [1.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    bad = np.array(
        [
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
        ],
        dtype=np.float32,
    )
    labels_int = np.array([0, 0, 1], dtype=np.int32)
    return global_sim, {"good": good, "bad": bad}, labels_int


def _components_cfg() -> SimpleNamespace:
    return SimpleNamespace(
        method="components",
        components_threshold_grid=[0.4, 0.6, 0.8],
        agglo_threshold_grid=[0.4, 0.6, 0.8],
    )


class FusionConfigValidationTests(unittest.TestCase):
    def test_validate_accepts_canonical_linear_optimizer(self) -> None:
        cfg = PipelineConfig()
        cfg.fusion.method = "linear"
        cfg.fusion.optimizer = "differential_evolution"

        cfg.validate()

    def test_validate_rejects_unknown_linear_optimizer(self) -> None:
        cfg = PipelineConfig()
        cfg.fusion.method = "linear"
        cfg.fusion.optimizer = "not-a-real-optimizer"

        with self.assertRaisesRegex(ValueError, "fusion.optimizer must be one of"):
            cfg.validate()

    def test_load_config_accepts_legacy_powell_alias(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "config.yaml"
            config_path.write_text(
                "fusion:\n"
                "  method: powell_linear\n",
                encoding="utf-8",
            )

            cfg = load_config(config_path)

        self.assertEqual(cfg.fusion.method, "powell_linear")
        self.assertEqual(cfg.fusion.optimizer, "powell")

    def test_validate_rejects_conflicting_legacy_alias_and_optimizer(self) -> None:
        cfg = PipelineConfig()
        cfg.fusion.method = "powell_linear"
        cfg.fusion.optimizer = "random_dirichlet"

        with self.assertRaisesRegex(ValueError, "conflicts with legacy fusion.method alias"):
            cfg.validate()

    def test_non_linear_methods_ignore_linear_optimizer_fields(self) -> None:
        cfg = PipelineConfig()
        cfg.fusion.method = "logistic"
        cfg.fusion.optimizer = "not-used-here"
        cfg.fusion.random_search_samples = 0
        cfg.fusion.de_maxiter = 0
        cfg.fusion.de_popsize = 1

        cfg.validate()


class LinearFusionOptimizerTests(unittest.TestCase):
    def test_random_dirichlet_is_reproducible(self) -> None:
        global_sim, local_sims, labels_int = _toy_linear_inputs()

        def fake_tuner(*, sim01, labels_int, cfg, connectivity):
            return float(sim01[0, 1] - sim01[0, 2]), {"threshold": 0.5, "backend": cfg.method}

        with patch("animalclef_pipeline.fusion.weighted_sum.tune_clustering_backend", side_effect=fake_tuner):
            result_a = optimize_linear_fusion(
                global_sim01=global_sim,
                channel_matrices=local_sims,
                labels_int=labels_int,
                clustering_cfg=_components_cfg(),
                optimizer="random_dirichlet",
                alpha_initial=0.9,
                optimize_alpha=False,
                alpha_min=0.05,
                alpha_max=0.95,
                weight_floor=0.0,
                entropy_reg=0.0,
                seed=42,
                random_search_samples=32,
            )
            result_b = optimize_linear_fusion(
                global_sim01=global_sim,
                channel_matrices=local_sims,
                labels_int=labels_int,
                clustering_cfg=_components_cfg(),
                optimizer="random_dirichlet",
                alpha_initial=0.9,
                optimize_alpha=False,
                alpha_min=0.05,
                alpha_max=0.95,
                weight_floor=0.0,
                entropy_reg=0.0,
                seed=42,
                random_search_samples=32,
            )

        self.assertEqual(result_a.weights, result_b.weights)
        self.assertAlmostEqual(result_a.alpha, result_b.alpha, places=8)
        self.assertAlmostEqual(result_a.objective_score, result_b.objective_score, places=8)
        self.assertGreater(result_a.weights["good"], result_a.weights["bad"])

    def test_differential_evolution_returns_normalized_weights_and_respects_floor(self) -> None:
        global_sim, local_sims, labels_int = _toy_linear_inputs()

        def fake_tuner(*, sim01, labels_int, cfg, connectivity):
            return float(sim01[0, 1] - sim01[0, 2]), {"threshold": 0.5}

        with patch("animalclef_pipeline.fusion.weighted_sum.tune_clustering_backend", side_effect=fake_tuner):
            result = optimize_linear_fusion(
                global_sim01=global_sim,
                channel_matrices=local_sims,
                labels_int=labels_int,
                clustering_cfg=_components_cfg(),
                optimizer="differential_evolution",
                alpha_initial=0.9,
                optimize_alpha=False,
                alpha_min=0.05,
                alpha_max=0.95,
                weight_floor=0.10,
                entropy_reg=0.0,
                seed=7,
                de_maxiter=8,
                de_popsize=4,
                de_polish=False,
            )

        self.assertAlmostEqual(sum(result.weights.values()), 1.0, places=6)
        self.assertGreaterEqual(min(result.weights.values()), 0.10 - 1e-6)
        self.assertGreater(result.weights["good"], result.weights["bad"])

    def test_fixed_alpha_is_preserved(self) -> None:
        global_sim, local_sims, labels_int = _toy_linear_inputs()

        def fake_tuner(*, sim01, labels_int, cfg, connectivity):
            return float(sim01[0, 1] - sim01[0, 2]), {"threshold": 0.5}

        with patch("animalclef_pipeline.fusion.weighted_sum.tune_clustering_backend", side_effect=fake_tuner):
            result = optimize_linear_fusion(
                global_sim01=global_sim,
                channel_matrices=local_sims,
                labels_int=labels_int,
                clustering_cfg=_components_cfg(),
                optimizer="powell",
                alpha_initial=0.73,
                optimize_alpha=False,
                alpha_min=0.05,
                alpha_max=0.95,
                weight_floor=0.0,
                entropy_reg=0.0,
                seed=5,
                num_restarts=1,
            )

        self.assertAlmostEqual(result.alpha, 0.73, places=8)

    def test_random_search_prefers_good_channel_with_real_components_backend(self) -> None:
        labels_int = np.array([0, 0, 1, 1], dtype=np.int32)
        global_sim = np.full((4, 4), 0.2, dtype=np.float32)
        np.fill_diagonal(global_sim, 1.0)
        good = np.array(
            [
                [1.0, 0.95, 0.0, 0.0],
                [0.95, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.95],
                [0.0, 0.0, 0.95, 1.0],
            ],
            dtype=np.float32,
        )
        bad = np.array(
            [
                [1.0, 0.0, 0.95, 0.95],
                [0.0, 1.0, 0.95, 0.95],
                [0.95, 0.95, 1.0, 0.0],
                [0.95, 0.95, 0.0, 1.0],
            ],
            dtype=np.float32,
        )

        result = optimize_linear_fusion(
            global_sim01=global_sim,
            channel_matrices={"good": good, "bad": bad},
            labels_int=labels_int,
            clustering_cfg=_components_cfg(),
            optimizer="random_dirichlet",
            alpha_initial=0.95,
            optimize_alpha=False,
            alpha_min=0.05,
            alpha_max=0.95,
            weight_floor=0.0,
            entropy_reg=0.0,
            seed=11,
            random_search_samples=32,
        )

        self.assertGreater(result.weights["good"], result.weights["bad"])
        self.assertGreater(result.objective_score, 0.9)

    def test_optimizer_calls_generic_tuner_with_requested_backend(self) -> None:
        global_sim, local_sims, labels_int = _toy_linear_inputs()
        seen_methods: list[str] = []

        def fake_tuner(*, sim01, labels_int, cfg, connectivity):
            seen_methods.append(str(cfg.method))
            return float(sim01[0, 1] - sim01[0, 2]), {"threshold": 0.5}

        with patch("animalclef_pipeline.fusion.weighted_sum.tune_clustering_backend", side_effect=fake_tuner):
            result = optimize_linear_fusion(
                global_sim01=global_sim,
                channel_matrices=local_sims,
                labels_int=labels_int,
                clustering_cfg=_components_cfg(),
                optimizer="powell",
                alpha_initial=0.9,
                optimize_alpha=False,
                alpha_min=0.05,
                alpha_max=0.95,
                weight_floor=0.0,
                entropy_reg=0.0,
                seed=19,
                num_restarts=1,
            )

        self.assertIn("components", seen_methods)
        self.assertGreater(result.weights["good"], result.weights["bad"])


class LearnedEdgeFusionFallbackTests(unittest.TestCase):
    def test_logistic_prediction_preserves_global_similarity_for_unscored_pairs(self) -> None:
        class _FixedLogisticModel:
            def predict_proba(self, x: np.ndarray) -> np.ndarray:
                n = int(x.shape[0])
                return np.column_stack(
                    [
                        np.full((n,), 0.15, dtype=np.float32),
                        np.full((n,), 0.85, dtype=np.float32),
                    ]
                )

        global_sim = np.array(
            [
                [1.0, 0.10, 0.70],
                [0.10, 1.0, 0.40],
                [0.70, 0.40, 1.0],
            ],
            dtype=np.float32,
        )
        local = {
            "chan": np.array(
                [
                    [0.0, 0.90, np.nan],
                    [0.90, 0.0, np.nan],
                    [np.nan, np.nan, 0.0],
                ],
                dtype=np.float32,
            )
        }

        out = predict_logistic_matrix(
            LogisticEdgeModel(feature_names=["global", "chan", "chan_isfinite"], model=_FixedLogisticModel()),
            global_sim01=global_sim,
            channel_matrices=local,
            pairs=[(0, 1)],
        )

        self.assertAlmostEqual(float(out[0, 1]), 0.85, places=6)
        self.assertAlmostEqual(float(out[0, 2]), 0.70, places=6)
        self.assertAlmostEqual(float(out[1, 2]), 0.40, places=6)
        self.assertTrue(np.allclose(out, out.T, atol=1e-6))

    def test_xgboost_prediction_preserves_global_similarity_for_unscored_pairs(self) -> None:
        class _FixedXGBModel:
            def predict_proba(self, x: np.ndarray) -> np.ndarray:
                n = int(x.shape[0])
                return np.column_stack(
                    [
                        np.full((n,), 0.40, dtype=np.float32),
                        np.full((n,), 0.60, dtype=np.float32),
                    ]
                )

        global_sim = np.array(
            [
                [1.0, 0.20, 0.65],
                [0.20, 1.0, 0.35],
                [0.65, 0.35, 1.0],
            ],
            dtype=np.float32,
        )
        local = {
            "chan": np.array(
                [
                    [0.0, 0.80, np.nan],
                    [0.80, 0.0, np.nan],
                    [np.nan, np.nan, 0.0],
                ],
                dtype=np.float32,
            )
        }

        out = predict_xgboost_matrix(
            XGBoostEdgeModel(feature_names=["global", "chan", "chan_isfinite"], model=_FixedXGBModel()),
            global_sim01=global_sim,
            channel_matrices=local,
            pairs=[(0, 1)],
        )

        self.assertAlmostEqual(float(out[0, 1]), 0.60, places=6)
        self.assertAlmostEqual(float(out[0, 2]), 0.65, places=6)
        self.assertAlmostEqual(float(out[1, 2]), 0.35, places=6)
        self.assertTrue(np.allclose(out, out.T, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
