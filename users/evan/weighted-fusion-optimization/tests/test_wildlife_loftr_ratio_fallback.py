from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from animalclef_pipeline.match.wildlife_backend import (
    _feature_count,
    _feature_counts_or_none,
    compute_wildlife_tools_matrices,
)


class _FakeImageDataset:
    def __init__(self, metadata: pd.DataFrame) -> None:
        self.metadata = metadata.reset_index(drop=True)
        self.transform = None
        self.col_label = "identity"
        self.load_label = True

    def __len__(self) -> int:
        return len(self.metadata)


class _FakeFeatureDataset:
    def __init__(self, features: list[object]) -> None:
        self.features = features


class _RecordingMatcher:
    def __init__(self, raw: np.ndarray, batch_size: int) -> None:
        self._raw = np.asarray(raw, dtype=np.float32)
        self.batch_size = int(batch_size)
        self.observed_batch_sizes: list[int] = []

    def __call__(self, dataset0, dataset1, pairs=None):
        self.observed_batch_sizes.append(int(self.batch_size))
        return self._raw


class WildlifeLoFTRRatioFallbackTests(unittest.TestCase):
    def setUp(self) -> None:
        self.meta_df = pd.DataFrame(
            {
                "path": ["a.jpg", "b.jpg"],
                "identity": ["id0", "id1"],
            }
        )
        self.pairs = [(0, 1)]

    def test_feature_count_accepts_keypoint_mapping(self) -> None:
        feature = {"keypoints": torch.randn(5, 2)}
        self.assertEqual(_feature_count(feature), 5)

    def test_feature_counts_return_none_for_tensor_backed_payloads(self) -> None:
        features = [torch.ones(3, 8, 8), torch.ones(3, 8, 8)]
        self.assertIsNone(_feature_counts_or_none(features))

    def test_tensor_backed_channel_falls_back_to_raw_match_counts(self) -> None:
        raw = np.array([[0.0, 4.0], [4.0, 0.0]], dtype=np.float32)
        matcher = _RecordingMatcher(raw=raw, batch_size=8)
        channel = SimpleNamespace(
            extractor=lambda dataset: _FakeFeatureDataset(
                [torch.ones(3, 8, 8), torch.ones(3, 8, 8)]
            ),
            matcher=matcher,
            transform=None,
        )

        with (
            patch(
                "animalclef_pipeline.match.wildlife_backend.make_image_dataset",
                return_value=_FakeImageDataset(self.meta_df),
            ),
            patch("animalclef_pipeline.match.wildlife_backend._log") as mock_log,
        ):
            matrices = compute_wildlife_tools_matrices(
                {"wt_loftr": channel},
                self.meta_df,
                root="",
                pairs=self.pairs,
                score_mode="match_ratio",
            )

        np.testing.assert_allclose(matrices["wt_loftr"], raw)
        self.assertEqual(matcher.observed_batch_sizes, [8])
        self.assertTrue(
            any("falling back to raw match counts" in str(call.args[0]) for call in mock_log.call_args_list)
        )

    def test_keypoint_channel_still_uses_ratio_normalization_and_forces_batch_size_one(self) -> None:
        raw = np.array([[0.0, 6.0], [6.0, 0.0]], dtype=np.float32)
        matcher = _RecordingMatcher(raw=raw, batch_size=8)
        channel = SimpleNamespace(
            extractor=lambda dataset: _FakeFeatureDataset(
                [
                    {"keypoints": torch.randn(2, 2), "descriptors": torch.randn(2, 128)},
                    {"keypoints": torch.randn(4, 2), "descriptors": torch.randn(4, 128)},
                ]
            ),
            matcher=matcher,
            transform=None,
        )

        with patch(
            "animalclef_pipeline.match.wildlife_backend.make_image_dataset",
            return_value=_FakeImageDataset(self.meta_df),
        ):
            matrices = compute_wildlife_tools_matrices(
                {"wt_disk_lg": channel},
                self.meta_df,
                root="",
                pairs=self.pairs,
                score_mode="match_ratio",
            )

        expected = np.array([[0.0, 3.0], [3.0, 0.0]], dtype=np.float32)
        np.testing.assert_allclose(matrices["wt_disk_lg"], expected)
        self.assertEqual(matcher.observed_batch_sizes, [1])


if __name__ == "__main__":
    unittest.main()
