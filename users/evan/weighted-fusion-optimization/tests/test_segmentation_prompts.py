from __future__ import annotations

import unittest

from animalclef_pipeline.config import PreprocessingConfig
from animalclef_pipeline.preprocess import build_pre_transform_for_mode
from animalclef_pipeline.preprocess.segment import _resolve_sam3_prompts


class Sam3PromptResolutionTests(unittest.TestCase):
    def test_seaturtle_prompt_profile_is_dataset_specific(self) -> None:
        positive, negative = _resolve_sam3_prompts("SeaTurtleID2022")

        self.assertIn("sea turtle", positive)
        self.assertIn("loggerhead turtle", positive)
        self.assertIn("water", negative)
        self.assertIn("diver", negative)

    def test_unknown_dataset_falls_back_to_generic_prompts(self) -> None:
        positive, negative = _resolve_sam3_prompts("UnknownDataset")

        self.assertEqual(positive, ["animal", "animal body"])
        self.assertEqual(negative, ["background", "person", "hand"])

    def test_build_pre_transform_threads_dataset_name_into_sam3_transform(self) -> None:
        cfg = PreprocessingConfig(
            seg_backend="sam3",
            seg_device="cpu",
            sam3_model_id="/tmp/fake-sam3-cache",
        )

        transform = build_pre_transform_for_mode(
            cfg,
            "sam3_masked_rgb_square_pad_fullframe",
            runtime_device="cpu",
            dataset_name="SeaTurtleID2022",
        )

        self.assertIsNotNone(transform)
        self.assertEqual(transform.dataset_name, "SeaTurtleID2022")
        self.assertEqual(transform.model_id, "/tmp/fake-sam3-cache")
        self.assertIn("sea turtle", transform.positive_prompts)
        self.assertIn("water", transform.negative_prompts)


if __name__ == "__main__":
    unittest.main()
