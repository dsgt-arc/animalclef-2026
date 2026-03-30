from __future__ import annotations

import unittest
import warnings

from animalclef_pipeline.config import PipelineConfig


class LocalChannelValidationTests(unittest.TestCase):
    def test_validate_accepts_supported_channel_names(self) -> None:
        cfg = PipelineConfig()
        cfg.local.wildlife_tools_channels = [
            "wt_aliked_lg",
            "wt_superpoint_lg",
            "wt_loftr",
        ]
        cfg.local.kornia_channels = [
            "kornia_keynet_smnn",
            "kornia_disk_adalam",
            "kornia_disk_lg",
        ]

        cfg.validate()

    def test_validate_rejects_unknown_wildlife_tools_channel(self) -> None:
        cfg = PipelineConfig()
        cfg.local.wildlife_tools_channels = ["wt_aliked_lg", "wt_typo_lg"]

        with self.assertRaisesRegex(ValueError, "local.wildlife_tools_channels"):
            cfg.validate()

    def test_validate_rejects_unknown_kornia_channel(self) -> None:
        cfg = PipelineConfig()
        cfg.local.kornia_channels = ["kornia_disk_adalam", "kornia_typo_smnn"]

        with self.assertRaisesRegex(ValueError, "local.kornia_channels"):
            cfg.validate()

    def test_validate_accepts_kornia_nested_matcher_config(self) -> None:
        cfg = PipelineConfig()
        cfg.local.kornia_channels = ["kornia_disk_lg"]
        cfg.local.kornia.lightglue_depth_confidence = -1
        cfg.local.kornia.lightglue_width_confidence = 0.9
        cfg.local.kornia.lightglue_filter_threshold = 0.2
        cfg.local.kornia.lightglue_n_layers = 7
        cfg.local.kornia.lightglue_compile_static_lengths = [256, 512]
        cfg.local.kornia.smnn_threshold = 0.8
        cfg.local.kornia.adalam_ransac_iters = 64

        cfg.validate()

    def test_validate_warns_for_kornia_noop_fields(self) -> None:
        cfg = PipelineConfig()
        cfg.local.kornia_channels = ["kornia_disk_lg"]
        cfg.local.pair_batch_size = 32
        cfg.local.pair_num_workers = 0
        cfg.local.local_max_kp = 1536

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cfg.validate()

        messages = [str(item.message) for item in caught]
        self.assertTrue(any("local.pair_batch_size only affects wildlife-tools" in msg for msg in messages))
        self.assertTrue(any("local.pair_num_workers only affects wildlife-tools" in msg for msg in messages))
        self.assertTrue(any("local.local_max_kp only affects wildlife-tools" in msg for msg in messages))


if __name__ == "__main__":
    unittest.main()
