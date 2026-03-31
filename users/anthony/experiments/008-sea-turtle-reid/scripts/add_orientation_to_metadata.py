"""Add orientation labels to padded data metadata.json files.

Cross-references competition metadata.csv with each sample's metadata.json
and adds the "orientation" field.

Usage: python scripts/add_orientation_to_metadata.py
  (safe to run on login node — just reads/writes small JSON files)
"""

import json
from pathlib import Path

import pandas as pd

METADATA_CSV = Path("~/scratch/animalclef-2026/data/animal-clef-2026/metadata.csv").expanduser()
PADDED_DATA = Path(__file__).parents[1] / "artifacts/magicpony-data-padded/train"


def main():
    df = pd.read_csv(METADATA_CSV)
    turtles = df[df["dataset"] == "SeaTurtleID2022"]

    # Build lookup: sample_name -> orientation
    orient_lookup = {}
    for _, row in turtles.iterrows():
        p = Path(row["path"])
        sample_name = f"{p.parent.name}_{p.stem}"
        orient_lookup[sample_name] = row.get("orientation", "")

    print(f"Lookup built: {len(orient_lookup)} entries")

    # Update each sample's metadata.json
    updated = 0
    skipped = 0
    missing = 0

    for sample_dir in sorted(PADDED_DATA.iterdir()):
        if not sample_dir.is_dir():
            continue

        meta_path = sample_dir / "metadata.json"
        if not meta_path.exists():
            continue

        orientation = orient_lookup.get(sample_dir.name, "")
        if not orientation:
            missing += 1
            continue

        with open(meta_path) as f:
            meta = json.load(f)

        if meta.get("orientation") == orientation:
            skipped += 1
            continue

        meta["orientation"] = orientation
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)

        updated += 1

    print(f"Updated: {updated}, Skipped (already set): {skipped}, Missing orientation: {missing}")

    # Print orientation distribution
    orientations = []
    for sample_dir in PADDED_DATA.iterdir():
        if not sample_dir.is_dir():
            continue
        meta_path = sample_dir / "metadata.json"
        if meta_path.exists():
            with open(meta_path) as f:
                meta = json.load(f)
            orientations.append(meta.get("orientation", "unknown"))

    from collections import Counter

    print("\nOrientation distribution:")
    for orient, count in Counter(orientations).most_common():
        print(f"  {orient:>10s}: {count}")


if __name__ == "__main__":
    main()
