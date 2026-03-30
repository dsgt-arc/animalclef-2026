from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from animalclef_pipeline.config import RetrievalRerankConfig, load_config
from animalclef_pipeline.shortlist import (
    build_knn_from_similarity,
    build_pairs_from_knn,
    k_reciprocal_jaccard_rerank,
)
from animalclef_pipeline.stages.shortlist_stage import run_shortlist


class RetrievalRerankTests(unittest.TestCase):
    def test_load_config_parses_retrieval_rerank(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "rerank-config.yaml"
            config_path.write_text(
                "\n".join(
                    [
                        "experiment:",
                        "  name: test-rerank-config",
                        "global:",
                        "  primary_model: megadescriptor-l-384",
                        "retrieval:",
                        "  k: 5",
                        "  b: 3",
                        "  mutual_knn: true",
                        "  rerank:",
                        "    method: k_reciprocal_jaccard",
                        "    k1: 9",
                        "    k2: 3",
                        "    lambda_value: 0.25",
                        "runtime:",
                        "  device: cpu",
                    ]
                ),
                encoding="utf-8",
            )

            cfg = load_config(config_path)

        self.assertEqual(cfg.retrieval.rerank.method, "k_reciprocal_jaccard")
        self.assertEqual(cfg.retrieval.rerank.k1, 9)
        self.assertEqual(cfg.retrieval.rerank.k2, 3)
        self.assertEqual(cfg.retrieval.rerank.lambda_value, 0.25)

    def test_run_shortlist_none_matches_raw_knn(self) -> None:
        sim = np.array(
            [
                [1.0, 0.92, 0.20, 0.10],
                [0.92, 1.0, 0.18, 0.12],
                [0.20, 0.18, 1.0, 0.95],
                [0.10, 0.12, 0.95, 1.0],
            ],
            dtype=np.float32,
        )

        expected_idx, expected_scores = build_knn_from_similarity(sim, k=2)
        expected_pairs = build_pairs_from_knn(expected_idx, mutual=True)

        result = run_shortlist(
            sim,
            k=2,
            b=2,
            mutual_knn=True,
            rerank_cfg=RetrievalRerankConfig(method="none"),
            with_connectivity=False,
        )

        self.assertTrue(np.array_equal(result.knn_indices, expected_idx))
        self.assertTrue(np.allclose(result.knn_scores, expected_scores))
        self.assertEqual(result.pairs, expected_pairs)
        self.assertEqual(result.local_pairs, expected_pairs)
        self.assertEqual(result.rerank_metadata["method"], "none")
        self.assertFalse(result.rerank_metadata["applied"])

    def test_k_reciprocal_jaccard_rerank_returns_symmetric_similarity(self) -> None:
        sim = np.array(
            [
                [1.0, 0.93, 0.89, 0.28, 0.24],
                [0.93, 1.0, 0.88, 0.31, 0.26],
                [0.89, 0.88, 1.0, 0.35, 0.30],
                [0.28, 0.31, 0.35, 1.0, 0.91],
                [0.24, 0.26, 0.30, 0.91, 1.0],
            ],
            dtype=np.float32,
        )

        reranked = k_reciprocal_jaccard_rerank(sim, k1=3, k2=2, lambda_value=0.3)

        self.assertEqual(reranked.shape, sim.shape)
        self.assertTrue(np.isfinite(reranked).all())
        self.assertTrue(np.allclose(reranked, reranked.T, atol=1e-6))
        self.assertTrue(np.allclose(np.diag(reranked), 1.0))
        self.assertGreaterEqual(float(np.min(reranked)), 0.0)
        self.assertLessEqual(float(np.max(reranked)), 1.0)


if __name__ == "__main__":
    unittest.main()
