"""Tests for masks.py — RLE decode, mask index build, resize."""

import json
from pathlib import Path

import numpy as np

from gaussian_fusion.masks import (
    MaskIndex,
    decode_rle_mask,
    get_foreground_mask,
    load_mask_index,
)


def _make_uncompressed_rle(mask: np.ndarray) -> dict:
    """Create an uncompressed COCO RLE dict from a binary mask.

    Uses pycocotools to encode, then returns the dict with string counts
    (as it would appear in the CSV).
    """
    from pycocotools import mask as mask_utils

    # pycocotools expects Fortran-order uint8
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode("utf-8")
    return {"size": list(rle["size"]), "counts": rle["counts"]}


class TestDecodeRleMask:
    def test_roundtrip(self):
        """Encode then decode should recover the original mask."""
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[10:50, 10:50] = 1  # 40x40 box

        rle = _make_uncompressed_rle(mask)
        decoded = decode_rle_mask(rle)

        np.testing.assert_array_equal(decoded, mask)

    def test_all_zeros(self):
        """Empty mask decodes correctly."""
        mask = np.zeros((32, 32), dtype=np.uint8)
        rle = _make_uncompressed_rle(mask)
        decoded = decode_rle_mask(rle)
        assert decoded.sum() == 0

    def test_all_ones(self):
        """Full mask decodes correctly."""
        mask = np.ones((32, 32), dtype=np.uint8)
        rle = _make_uncompressed_rle(mask)
        decoded = decode_rle_mask(rle)
        assert decoded.sum() == 32 * 32

    def test_counts_as_bytes(self):
        """If counts is already bytes, decode still works."""
        mask = np.zeros((16, 16), dtype=np.uint8)
        mask[4:12, 4:12] = 1
        rle = _make_uncompressed_rle(mask)
        rle["counts"] = rle["counts"].encode("utf-8")
        decoded = decode_rle_mask(rle)
        np.testing.assert_array_equal(decoded, mask)


class TestLoadMaskIndex:
    def _write_csv(self, tmpdir: Path, rows: list[dict]) -> Path:
        """Write a minimal metadata CSV."""
        csv_path = tmpdir / "metadata.csv"
        import csv

        fieldnames = ["source", "unique_name", "path", "mask", "pose"]
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        return csv_path

    def test_load_all(self, tmp_path):
        """Loading without identity filter returns all masks."""
        mask1 = np.zeros((32, 32), dtype=np.uint8)
        mask1[5:25, 5:25] = 1

        rows = [
            {
                "source": "test",
                "unique_name": "lynx_006",
                "path": "CzechLynx/region/lynx_006/18002_lynx_006.jpg",
                "mask": json.dumps(_make_uncompressed_rle(mask1)),
                "pose": "{}",
            },
            {
                "source": "test",
                "unique_name": "lynx_007",
                "path": "CzechLynx/region/lynx_007/99999_lynx_007.jpg",
                "mask": json.dumps(_make_uncompressed_rle(mask1)),
                "pose": "{}",
            },
        ]
        csv_path = self._write_csv(tmp_path, rows)
        index = load_mask_index(csv_path)
        assert "18002" in index.masks
        assert "99999" in index.masks

    def test_filter_by_identity(self, tmp_path):
        """Identity filter only loads matching rows."""
        mask1 = np.zeros((32, 32), dtype=np.uint8)
        mask1[5:25, 5:25] = 1

        rows = [
            {
                "source": "test",
                "unique_name": "lynx_006",
                "path": "CzechLynx/region/lynx_006/18002_lynx_006.jpg",
                "mask": json.dumps(_make_uncompressed_rle(mask1)),
                "pose": "{}",
            },
            {
                "source": "test",
                "unique_name": "lynx_007",
                "path": "CzechLynx/region/lynx_007/99999_lynx_007.jpg",
                "mask": json.dumps(_make_uncompressed_rle(mask1)),
                "pose": "{}",
            },
        ]
        csv_path = self._write_csv(tmp_path, rows)
        index = load_mask_index(csv_path, identity="lynx_006")
        assert "18002" in index.masks
        assert "99999" not in index.masks

    def test_empty_mask_field_skipped(self, tmp_path):
        """Rows with empty mask field are skipped."""
        rows = [
            {
                "source": "test",
                "unique_name": "lynx_006",
                "path": "CzechLynx/region/lynx_006/18002_lynx_006.jpg",
                "mask": "",
                "pose": "{}",
            },
        ]
        csv_path = self._write_csv(tmp_path, rows)
        index = load_mask_index(csv_path)
        assert len(index.masks) == 0


class TestGetForegroundMask:
    def test_lookup_with_img_prefix(self):
        """image_id with 'img_' prefix resolves correctly."""
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[10:50, 10:50] = 1
        rle = _make_uncompressed_rle(mask)

        index = MaskIndex(masks={"18002": rle})
        result = get_foreground_mask(index, "img_18002")

        assert result is not None
        np.testing.assert_array_equal(result, mask)

    def test_lookup_without_prefix(self):
        """Numeric image_id works directly."""
        mask = np.ones((32, 32), dtype=np.uint8)
        rle = _make_uncompressed_rle(mask)

        index = MaskIndex(masks={"18002": rle})
        result = get_foreground_mask(index, "18002")

        assert result is not None
        assert result.sum() == 32 * 32

    def test_missing_returns_none(self):
        """Unknown image_id returns None."""
        index = MaskIndex(masks={})
        assert get_foreground_mask(index, "img_99999") is None

    def test_resize(self):
        """Mask is resized to target_size."""
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[16:48, 16:48] = 1
        rle = _make_uncompressed_rle(mask)

        index = MaskIndex(masks={"18002": rle})
        result = get_foreground_mask(index, "18002", target_size=(128, 128))

        assert result is not None
        assert result.shape == (128, 128)
        # Center should still be 1
        assert result[64, 64] == 1
        # Corner should still be 0
        assert result[0, 0] == 0

    def test_no_resize_when_matching(self):
        """No resize when mask already matches target_size."""
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[10:50, 10:50] = 1
        rle = _make_uncompressed_rle(mask)

        index = MaskIndex(masks={"18002": rle})
        result = get_foreground_mask(index, "18002", target_size=(64, 64))

        assert result is not None
        np.testing.assert_array_equal(result, mask)
