from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image

from animalclef_pipeline.config import PipelineConfig, load_config
from animalclef_pipeline.data.datamodule import make_image_dataset
from animalclef_pipeline.data.metadata import DatasetBundle
from animalclef_pipeline.dataset_split import prepare_dataset_split
from animalclef_pipeline.preprocess.orientation import (
    MetadataOrientationCanonicalizer,
    build_orientation_row_transform,
    rotation_degrees_for_orientation,
)


def _image_to_array(image: Image.Image) -> np.ndarray:
    return np.asarray(image, dtype=np.uint8)


def _build_test_image() -> Image.Image:
    rgb = np.array(
        [
            [[255, 0, 0], [0, 255, 0], [0, 0, 255]],
            [[255, 255, 0], [255, 0, 255], [0, 255, 255]],
        ],
        dtype=np.uint8,
    )
    return Image.fromarray(rgb)


class _FakeImageDataset:
    IMAGES: dict[str, Image.Image] = {}

    def __init__(self, metadata, root, transform, col_path, col_label, load_label):
        self.metadata = metadata.reset_index(drop=True).copy()
        self.root = root
        self.transform = transform
        self.col_path = col_path
        self.col_label = col_label
        self.load_label = load_label
        self.labels = self.metadata[col_label].tolist() if load_label else []

    def __len__(self) -> int:
        return len(self.metadata)

    def get_image(self, img_path):
        return self.IMAGES[str(img_path)].copy()


class OrientationConfigParsingTests(unittest.TestCase):
    def test_load_config_parses_orientation_block(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "orientation-config.yaml"
            config_path.write_text(
                "\n".join(
                    [
                        "experiment:",
                        "  name: test-orientation-config",
                        "preprocessing:",
                        "  orientation:",
                        "    enabled: true",
                        "    datasets: [SalamanderID2025]",
                        "    strategy: metadata_label_rotation",
                        "    canonical_target: top",
                        "    apply_to_global: true",
                        "    apply_to_local: false",
                        "    fallback_mode: passthrough",
                        "global:",
                        "  primary_model: megadescriptor-l-384",
                        "runtime:",
                        "  device: cpu",
                    ]
                ),
                encoding="utf-8",
            )

            cfg = load_config(config_path)

        self.assertTrue(cfg.preprocessing.orientation.enabled)
        self.assertEqual(cfg.preprocessing.orientation.datasets, ["SalamanderID2025"])
        self.assertEqual(cfg.preprocessing.orientation.strategy, "metadata_label_rotation")
        self.assertEqual(cfg.preprocessing.orientation.canonical_target, "top")
        self.assertTrue(cfg.preprocessing.orientation.apply_to_global)
        self.assertFalse(cfg.preprocessing.orientation.apply_to_local)
        self.assertEqual(cfg.preprocessing.orientation.fallback_mode, "passthrough")


class OrientationTransformTests(unittest.TestCase):
    def test_rotation_degrees_match_sal13_mapping(self) -> None:
        self.assertEqual(rotation_degrees_for_orientation("top", canonical_target="top"), 0)
        self.assertEqual(rotation_degrees_for_orientation("right", canonical_target="top"), 90)
        self.assertEqual(rotation_degrees_for_orientation("bottom", canonical_target="top"), 180)
        self.assertEqual(rotation_degrees_for_orientation("left", canonical_target="top"), 270)

    def test_metadata_canonicalizer_rotates_right_view_to_top(self) -> None:
        image = _build_test_image()
        row = {"orientation": "right", "image_id": "img-1"}
        transform = MetadataOrientationCanonicalizer(canonical_target="top")

        out = transform(row, image)

        expected = image.transpose(Image.Transpose.ROTATE_90)
        self.assertTrue(np.array_equal(_image_to_array(out), _image_to_array(expected)))

    def test_metadata_canonicalizer_passthrough_on_unknown(self) -> None:
        image = _build_test_image()
        row = {"orientation": "unknown", "image_id": "img-2"}
        transform = MetadataOrientationCanonicalizer(
            canonical_target="top",
            fallback_mode="passthrough",
        )

        out = transform(row, image)

        self.assertTrue(np.array_equal(_image_to_array(out), _image_to_array(image)))

    def test_metadata_canonicalizer_errors_on_unknown_when_requested(self) -> None:
        image = _build_test_image()
        row = {"orientation": "unknown", "image_id": "img-3"}
        transform = MetadataOrientationCanonicalizer(
            canonical_target="top",
            fallback_mode="error",
        )

        with self.assertRaisesRegex(ValueError, "img-3"):
            transform(row, image)

    def test_build_orientation_row_transform_respects_dataset_and_scope(self) -> None:
        cfg = PipelineConfig()
        cfg.preprocessing.orientation.enabled = True
        cfg.preprocessing.orientation.datasets = ["SalamanderID2025"]
        cfg.preprocessing.orientation.apply_to_global = True
        cfg.preprocessing.orientation.apply_to_local = False

        global_tf = build_orientation_row_transform(
            cfg.preprocessing,
            "SalamanderID2025",
            apply_to="global",
        )
        local_tf = build_orientation_row_transform(
            cfg.preprocessing,
            "SalamanderID2025",
            apply_to="local",
        )
        other_tf = build_orientation_row_transform(
            cfg.preprocessing,
            "SeaTurtleID2022",
            apply_to="global",
        )

        self.assertIsNotNone(global_tf)
        self.assertIsNone(local_tf)
        self.assertIsNone(other_tf)


class DatasetWrapperOrientationTests(unittest.TestCase):
    def test_make_image_dataset_applies_row_transform_before_item_return(self) -> None:
        metadata = pd.DataFrame(
            [
                {
                    "dataset": "SalamanderID2025",
                    "split": "train",
                    "path": "img-a.png",
                    "image_id": "img-a",
                    "identity": "id-a",
                    "orientation": "right",
                    "species": "salamander",
                }
            ]
        )
        _FakeImageDataset.IMAGES = {"img-a.png": _build_test_image()}
        fake_module = types.ModuleType("wildlife_tools.data")
        fake_module.ImageDataset = _FakeImageDataset
        row_transform = MetadataOrientationCanonicalizer(canonical_target="top")

        with patch.dict(sys.modules, {"wildlife_tools.data": fake_module}):
            ds = make_image_dataset(
                metadata=metadata,
                root="",
                transform=None,
                load_label=True,
                row_transform=row_transform,
            )
            image, label = ds[0]

        expected = _build_test_image().transpose(Image.Transpose.ROTATE_90)
        self.assertEqual(label, "id-a")
        self.assertTrue(np.array_equal(_image_to_array(image), _image_to_array(expected)))

    def test_premasked_dataset_keeps_row_transform_behavior(self) -> None:
        metadata = pd.DataFrame(
            [
                {
                    "dataset": "SalamanderID2025",
                    "split": "train",
                    "path": "img-b.png",
                    "image_id": "img-b",
                    "identity": "id-b",
                    "orientation": "right",
                    "species": "salamander",
                }
            ]
        )
        raw = _build_test_image()
        _FakeImageDataset.IMAGES = {"img-b.png": raw}
        fake_module = types.ModuleType("wildlife_tools.data")
        fake_module.ImageDataset = _FakeImageDataset
        row_transform = MetadataOrientationCanonicalizer(canonical_target="top")

        with patch.dict(sys.modules, {"wildlife_tools.data": fake_module}):
            base_ds = make_image_dataset(
                metadata=metadata,
                root="",
                transform=None,
                load_label=True,
                row_transform=row_transform,
            )
            image = base_ds.get_row_image(0)
            mask = np.full((image.height, image.width), 255, dtype=np.uint8)
            masked = _image_to_array(image) * (mask > 0)[..., None]
            label = base_ds.labels[0]

        expected = raw.transpose(Image.Transpose.ROTATE_90)
        self.assertEqual(label, "id-b")
        self.assertTrue(np.array_equal(masked, _image_to_array(expected)))


class OrientationPipelinePlumbingTests(unittest.TestCase):
    def test_prepare_dataset_split_resolves_global_and_local_row_transforms(self) -> None:
        cfg = PipelineConfig()
        cfg.runtime.device = "cpu"
        cfg.preprocessing.orientation.enabled = True
        cfg.preprocessing.orientation.datasets = ["SalamanderID2025"]
        cfg.preprocessing.orientation.apply_to_global = True
        cfg.preprocessing.orientation.apply_to_local = False

        train_df = pd.DataFrame(
            [
                {
                    "dataset": "SalamanderID2025",
                    "split": "train",
                    "path": "a.png",
                    "image_id": "a",
                    "identity": "id-1",
                    "orientation": "top",
                    "species": "salamander",
                },
                {
                    "dataset": "SalamanderID2025",
                    "split": "train",
                    "path": "b.png",
                    "image_id": "b",
                    "identity": "id-1",
                    "orientation": "right",
                    "species": "salamander",
                },
                {
                    "dataset": "SalamanderID2025",
                    "split": "train",
                    "path": "c.png",
                    "image_id": "c",
                    "identity": "id-2",
                    "orientation": "top",
                    "species": "salamander",
                },
                {
                    "dataset": "SalamanderID2025",
                    "split": "train",
                    "path": "d.png",
                    "image_id": "d",
                    "identity": "id-2",
                    "orientation": "right",
                    "species": "salamander",
                },
            ]
        )
        test_df = pd.DataFrame(
            [
                {
                    "dataset": "SalamanderID2025",
                    "split": "test",
                    "path": "e.png",
                    "image_id": "e",
                    "identity": None,
                    "orientation": "top",
                    "species": "salamander",
                }
            ]
        )
        bundle = DatasetBundle(name="SalamanderID2025", train_df=train_df, test_df=test_df)

        with tempfile.TemporaryDirectory() as tmp_dir:
            state = prepare_dataset_split(
                cfg=cfg,
                bundle=bundle,
                out_root=Path(tmp_dir),
                use_identity_cv=False,
            )

        self.assertIsNotNone(state.global_row_transform)
        self.assertIsNone(state.local_row_transform)


if __name__ == "__main__":
    unittest.main()
