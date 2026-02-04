"""Tests for CzechLynx dataset access."""

import pytest


class TestCzechLynxImport:
    """Tests for CzechLynx dataset import."""

    def test_wildlife_datasets_import(self):
        """wildlife-datasets package should import."""
        try:
            import wildlife_datasets

            assert wildlife_datasets is not None
        except ImportError:
            pytest.skip("wildlife-datasets not installed")

    def test_czechlynx_class_exists(self):
        """CzechLynx class should exist in wildlife_datasets."""
        from wildlife_datasets.datasets import CzechLynx

        assert CzechLynx is not None


class TestCzechLynxDataset:
    """Tests for CzechLynx dataset access (requires data)."""

    def test_dataset_loads(self, czechlynx_root):
        """CzechLynx dataset should load from root."""
        from wildlife_datasets.datasets import CzechLynx

        ds = CzechLynx(root=str(czechlynx_root))
        assert ds is not None

    def test_dataset_has_images(self, czechlynx_root):
        """CzechLynx should have images."""
        from wildlife_datasets.datasets import CzechLynx

        ds = CzechLynx(root=str(czechlynx_root))
        assert len(ds) > 0

    def test_dataset_has_identities(self, czechlynx_root):
        """CzechLynx should have individual identities."""
        from wildlife_datasets.datasets import CzechLynx

        ds = CzechLynx(root=str(czechlynx_root))
        df = ds.df

        assert "identity" in df.columns
        unique_ids = df["identity"].nunique()
        assert unique_ids > 0

    def test_dataset_has_paths(self, czechlynx_root):
        """CzechLynx images should have valid paths."""
        from wildlife_datasets.datasets import CzechLynx

        ds = CzechLynx(root=str(czechlynx_root))
        df = ds.df

        assert "path" in df.columns

        # Check a few paths exist
        for _, row in df.head(5).iterrows():
            img_path = czechlynx_root / row["path"]
            assert img_path.exists(), f"Image not found: {img_path}"


class TestDataPreparation:
    """Tests for data preparation utilities."""

    def test_resize_image(self):
        """resize_image should work on numpy arrays."""
        import numpy as np
        from lynx_stitching.data.prepare import resize_image

        image = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
        resized = resize_image(image, size=256)

        assert resized.shape == (256, 256, 3)
        assert resized.dtype == np.uint8

    def test_resize_mask(self):
        """resize_mask should work on numpy arrays."""
        import numpy as np
        from lynx_stitching.data.prepare import resize_mask

        mask = np.random.randint(0, 2, (480, 640), dtype=np.uint8)
        resized = resize_mask(mask, size=256)

        assert resized.shape == (256, 256)
        assert resized.dtype == np.uint8
        assert set(np.unique(resized)).issubset({0, 1})

    def test_prepare_image_for_fauna(self):
        """prepare_image_for_fauna should produce correct format."""
        import numpy as np
        from lynx_stitching.data.prepare import prepare_image_for_fauna

        image = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
        mask = np.random.randint(0, 2, (480, 640), dtype=np.uint8)

        resized_img, resized_mask = prepare_image_for_fauna(image, mask, size=256)

        assert resized_img.shape == (256, 256, 3)
        assert resized_mask.shape == (256, 256)
