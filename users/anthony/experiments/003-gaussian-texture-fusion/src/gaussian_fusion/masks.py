"""Decode COCO RLE segmentation masks from CzechLynx metadata CSV.

The CzechLynx dataset stores per-image segmentation masks as COCO RLE
(Run-Length Encoding) in the `mask` column of metadata.csv.  This module
loads the index and decodes masks on demand.

Key mapping:
    prepared  img_18002_rgb.png  →  numeric "18002"
    metadata  CzechLynx/.../18002_lynx_006.jpg  →  path column
"""

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class MaskIndex:
    """Index mapping numeric image IDs to their COCO RLE mask dicts.

    Attributes:
        masks: ``{numeric_id: {"size": [H, W], "counts": "..."}}``
    """

    masks: dict[str, dict] = field(default_factory=dict)


def load_mask_index(metadata_csv: Path, identity: str | None = None) -> MaskIndex:
    """Build a MaskIndex from the CzechLynx metadata CSV.

    Args:
        metadata_csv: Path to ``metadata.csv``.
        identity: If given, only load masks for this individual
            (``unique_name`` column).

    Returns:
        MaskIndex keyed by numeric image ID (e.g. ``"18002"``).
    """
    index = MaskIndex()
    with open(metadata_csv, newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if identity and row["unique_name"] != identity:
                continue

            mask_str = row.get("mask", "")
            if not mask_str:
                continue

            # Extract numeric ID from path like "CzechLynx/.../18002_lynx_006.jpg"
            img_filename = Path(row["path"]).stem  # "18002_lynx_006"
            numeric_id = img_filename.split("_")[0]  # "18002"

            rle = json.loads(mask_str)
            index.masks[numeric_id] = rle

    return index


def decode_rle_mask(rle_dict: dict) -> np.ndarray:
    """Decode a COCO RLE mask dict to a binary ``[H, W]`` uint8 array.

    The ``counts`` field may be a string (compressed RLE) or a list of ints
    (uncompressed RLE).  pycocotools expects bytes for the string variant.
    """
    from pycocotools import mask as mask_utils

    # pycocotools expects bytes, but CSV stores as str
    rle = dict(rle_dict)  # shallow copy
    if isinstance(rle["counts"], str):
        rle["counts"] = rle["counts"].encode("utf-8")

    return mask_utils.decode(rle).astype(np.uint8)  # [H, W]


def get_foreground_mask(
    mask_index: MaskIndex,
    image_id: str,
    target_size: tuple[int, int] | None = None,
) -> np.ndarray | None:
    """Get a binary foreground mask for ``image_id``.

    Args:
        mask_index: Pre-loaded MaskIndex.
        image_id: Prepared image stem like ``"img_18002"`` or numeric ``"18002"``.
        target_size: Optional ``(H, W)`` to resize the mask via nearest-neighbor.

    Returns:
        ``[H, W]`` uint8 array (0/1), or ``None`` if the image has no mask.
    """
    numeric_id = image_id.removeprefix("img_")
    rle = mask_index.masks.get(numeric_id)
    if rle is None:
        return None

    mask = decode_rle_mask(rle)

    if target_size is not None and (mask.shape[0], mask.shape[1]) != target_size:
        from PIL import Image

        mask_pil = Image.fromarray(mask * 255, mode="L")
        mask_pil = mask_pil.resize((target_size[1], target_size[0]), Image.NEAREST)
        mask = (np.array(mask_pil) > 127).astype(np.uint8)

    return mask
