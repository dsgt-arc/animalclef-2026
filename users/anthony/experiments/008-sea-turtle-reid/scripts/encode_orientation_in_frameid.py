"""Encode orientation as video_frame_id in metadata.json.

Maps orientation labels to integers and stores them in the video_frame_id
field, which MagicPony's ImageDataset already returns as part of bbox.
This avoids modifying the vendor dataset loader.

Encoding:
  0 = unknown
  1 = left
  2 = right
  3 = topleft
  4 = topright
  5 = top
  6 = front
  7 = down

Usage: python scripts/encode_orientation_in_frameid.py
"""

import json
from pathlib import Path

PADDED_DATA = Path(__file__).parents[1] / "artifacts/magicpony-data-padded/train"

ORIENT_TO_ID = {
    "left": 1,
    "right": 2,
    "topleft": 3,
    "topright": 4,
    "top": 5,
    "front": 6,
    "down": 7,
}


def main():
    updated = 0
    for sample_dir in sorted(PADDED_DATA.iterdir()):
        if not sample_dir.is_dir():
            continue
        meta_path = sample_dir / "metadata.json"
        if not meta_path.exists():
            continue

        with open(meta_path) as f:
            meta = json.load(f)

        orientation = meta.get("orientation", "")
        orient_id = ORIENT_TO_ID.get(orientation, 0)

        if meta.get("video_frame_id") == orient_id:
            continue

        meta["video_frame_id"] = orient_id
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)
        updated += 1

    print(f"Updated {updated} samples with orientation-encoded frame IDs")

    # Verify
    from collections import Counter

    counts = Counter()
    for sample_dir in PADDED_DATA.iterdir():
        if not sample_dir.is_dir():
            continue
        meta_path = sample_dir / "metadata.json"
        if meta_path.exists():
            with open(meta_path) as f:
                meta = json.load(f)
            counts[meta.get("video_frame_id", -1)] += 1

    id_to_orient = {v: k for k, v in ORIENT_TO_ID.items()}
    print("\nDistribution:")
    for fid, count in sorted(counts.items()):
        name = id_to_orient.get(fid, "unknown")
        print(f"  {fid} ({name:>10s}): {count}")


if __name__ == "__main__":
    main()
