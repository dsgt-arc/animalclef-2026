from __future__ import annotations

import sys
import types
import unittest
import warnings
from unittest.mock import Mock, patch

import torch

from animalclef_pipeline.match.kornia_backend import (
    KorniaChannelSpec,
    KorniaLocalChannel,
    build_kornia_channels,
)
from animalclef_pipeline.config import LocalConfig
from animalclef_pipeline.match.lightglue import build_kornia_lightglue_matcher


def _make_lafs(n: int) -> torch.Tensor:
    lafs = torch.zeros(1, n, 2, 3, dtype=torch.float32)
    lafs[0, :, 0, 0] = 1.0
    lafs[0, :, 1, 1] = 1.0
    lafs[0, :, 0, 2] = torch.arange(n, dtype=torch.float32)
    lafs[0, :, 1, 2] = torch.arange(n, dtype=torch.float32)
    return lafs


class KorniaDiskLightGlueChannelTests(unittest.TestCase):
    def test_build_kornia_lightglue_matcher_uses_feature_name_keyword(self) -> None:
        class InnerMatcher:
            def __init__(self) -> None:
                self.compile_calls: list[tuple[str, tuple[int, ...]]] = []

            def compile(self, *, mode: str, static_lengths: tuple[int, ...]) -> None:
                self.compile_calls.append((mode, static_lengths))

        class Matcher:
            def __init__(self, *, feature_name: str, params: dict | None = None) -> None:
                self.feature_name = feature_name
                self.params = params
                self.to_device = None
                self.eval_called = False
                self.matcher = InnerMatcher()

            def to(self, device: str):
                self.to_device = device
                return self

            def eval(self):
                self.eval_called = True
                return self

        feature_module = types.ModuleType("kornia.feature")
        feature_module.LightGlueMatcher = Matcher
        kornia_module = types.ModuleType("kornia")
        kornia_module.feature = feature_module

        with patch.dict(sys.modules, {"kornia": kornia_module, "kornia.feature": feature_module}):
            matcher = build_kornia_lightglue_matcher(
                "disk",
                device="cuda:0",
                params={"depth_confidence": 0.7},
                compile_enabled=True,
            )

        self.assertEqual(matcher.feature_name, "disk")
        self.assertEqual(matcher.params, {"depth_confidence": 0.7})
        self.assertEqual(matcher.to_device, "cuda:0")
        self.assertTrue(matcher.eval_called)
        self.assertEqual(
            matcher.matcher.compile_calls,
            [("reduce-overhead", (256, 512, 768, 1024, 1280, 1536))],
        )

    def test_build_kornia_lightglue_matcher_falls_back_to_features_keyword(self) -> None:
        class Matcher:
            def __init__(self, *, features: str, params: dict | None = None) -> None:
                self.features = features
                self.params = params
                self.to_device = None
                self.eval_called = False

            def to(self, device: str):
                self.to_device = device
                return self

            def eval(self):
                self.eval_called = True
                return self

        feature_module = types.ModuleType("kornia.feature")
        feature_module.LightGlueMatcher = Matcher
        kornia_module = types.ModuleType("kornia")
        kornia_module.feature = feature_module

        with patch.dict(sys.modules, {"kornia": kornia_module, "kornia.feature": feature_module}):
            matcher = build_kornia_lightglue_matcher("disk", device="cpu", params={"width_confidence": 0.8})

        self.assertEqual(matcher.features, "disk")
        self.assertEqual(matcher.params, {"width_confidence": 0.8})
        self.assertEqual(matcher.to_device, "cpu")
        self.assertTrue(matcher.eval_called)

    def test_build_kornia_lightglue_matcher_warns_when_compile_is_unavailable(self) -> None:
        class Matcher:
            def __init__(self, *, feature_name: str, params: dict | None = None) -> None:
                self.feature_name = feature_name
                self.params = params

            def to(self, device: str):
                return self

            def eval(self):
                return self

        feature_module = types.ModuleType("kornia.feature")
        feature_module.LightGlueMatcher = Matcher
        kornia_module = types.ModuleType("kornia")
        kornia_module.feature = feature_module

        with patch.dict(sys.modules, {"kornia": kornia_module, "kornia.feature": feature_module}):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                matcher = build_kornia_lightglue_matcher("disk", device="cuda:0", compile_enabled=True)

        self.assertEqual(matcher.feature_name, "disk")
        self.assertTrue(any("does not expose compile" in str(item.message) for item in caught))

    def test_build_kornia_channels_includes_disk_lightglue(self) -> None:
        cfg = LocalConfig()
        cfg.kornia_channels = ["kornia_disk_lg"]
        cfg.match_score_mode = "match_ratio"
        cfg.kornia.smnn_threshold = 0.82
        cfg.kornia.lightglue_depth_confidence = 0.7
        cfg.kornia.lightglue_compile = True

        with patch("animalclef_pipeline.match.kornia_backend.KorniaLocalChannel") as mock_channel:
            mock_channel.side_effect = lambda **kwargs: kwargs
            channels = build_kornia_channels(cfg, device="cpu")

        self.assertIn("kornia_disk_lg", channels)
        spec = channels["kornia_disk_lg"]["spec"]
        self.assertEqual(spec.extractor_type, "disk")
        self.assertEqual(spec.matcher_type, "lightglue")
        self.assertEqual(spec.lightglue_features, "disk")
        self.assertEqual(channels["kornia_disk_lg"]["smnn_threshold"], 0.82)
        self.assertEqual(channels["kornia_disk_lg"]["lightglue_params"]["depth_confidence"], 0.7)
        self.assertTrue(channels["kornia_disk_lg"]["lightglue_compile"])

    def test_lightglue_score_pair_uses_match_ratio(self) -> None:
        channel = object.__new__(KorniaLocalChannel)
        channel.spec = KorniaChannelSpec(
            "kornia_disk_lg",
            "disk",
            "lightglue",
            lightglue_features="disk",
        )
        channel.score_mode = "match_ratio"
        channel.matcher = Mock(
            return_value=(
                torch.tensor([[0.9], [0.8]], dtype=torch.float32),
                torch.tensor([[0, 0], [2, 1]], dtype=torch.long),
            )
        )
        channel._cache = {
            0: (_make_lafs(3), torch.randn(1, 3, 128), (40, 50)),
            1: (_make_lafs(4), torch.randn(1, 4, 128), (32, 48)),
        }

        score = channel.score_pair(0, 1)

        self.assertAlmostEqual(score, 2.0 / 3.0, places=6)
        _, kwargs = channel.matcher.call_args
        self.assertEqual(kwargs["hw1"], (40, 50))
        self.assertEqual(kwargs["hw2"], (32, 48))

    def test_smnn_score_pair_uses_configured_threshold(self) -> None:
        channel = object.__new__(KorniaLocalChannel)
        channel.spec = KorniaChannelSpec("kornia_disk_smnn", "disk", "smnn")
        channel.score_mode = "matches"
        channel.smnn_threshold = 0.77
        channel._kf = Mock()
        channel._kf.match_smnn.return_value = (
            torch.tensor([[0.9]], dtype=torch.float32),
            torch.tensor([[0, 0]], dtype=torch.long),
        )
        channel._cache = {
            0: (_make_lafs(3), torch.randn(1, 3, 128), (20, 20)),
            1: (_make_lafs(3), torch.randn(1, 3, 128), (20, 20)),
        }

        channel.score_pair(0, 1)

        _, kwargs = channel._kf.match_smnn.call_args
        self.assertEqual(kwargs["th"], 0.77)

    def test_adalam_score_pair_uses_configured_params(self) -> None:
        channel = object.__new__(KorniaLocalChannel)
        channel.spec = KorniaChannelSpec("kornia_disk_adalam", "disk", "adalam")
        channel.score_mode = "matches"
        channel.adalam_config = {"ransac_iters": 32}
        channel._kf = Mock()
        channel._kf.match_adalam.return_value = (
            torch.tensor([[0.9]], dtype=torch.float32),
            torch.tensor([[0, 0]], dtype=torch.long),
        )
        channel._cache = {
            0: (_make_lafs(3), torch.randn(1, 3, 128), (20, 20)),
            1: (_make_lafs(3), torch.randn(1, 3, 128), (20, 20)),
        }

        channel.score_pair(0, 1)

        _, kwargs = channel._kf.match_adalam.call_args
        self.assertEqual(kwargs["config"], {"ransac_iters": 32})

    def test_lightglue_score_pair_short_circuits_on_too_few_features(self) -> None:
        channel = object.__new__(KorniaLocalChannel)
        channel.spec = KorniaChannelSpec(
            "kornia_disk_lg",
            "disk",
            "lightglue",
            lightglue_features="disk",
        )
        channel.score_mode = "matches"
        channel.matcher = Mock()
        channel._cache = {
            0: (_make_lafs(1), torch.randn(1, 1, 128), (20, 20)),
            1: (_make_lafs(4), torch.randn(1, 4, 128), (20, 20)),
        }

        score = channel.score_pair(0, 1)

        self.assertEqual(score, 0.0)
        channel.matcher.assert_not_called()


if __name__ == "__main__":
    unittest.main()
