"""Image selection stratified by orientation."""

import pandas as pd


def select_images(
    metadata: pd.DataFrame,
    species: str,
    n_images: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Select representative images from a species dataset.

    Stratifies by orientation: picks one per unique orientation value,
    fills remaining slots randomly from different identities.

    For TexasHornedLizards (no train split), uses test split.
    """
    df = metadata[metadata["dataset"] == species].copy()

    # Use train split when available, test otherwise
    if "train" in df["split"].values:
        df = df[df["split"] == "train"]
    else:
        df = df[df["split"] == "test"]

    if len(df) == 0:
        return pd.DataFrame(columns=["image_id", "path"])

    selected = []

    # Pick one image per unique orientation
    if "orientation" in df.columns:
        orientations = df["orientation"].dropna().unique()
        for orient in orientations:
            candidates = df[df["orientation"] == orient]
            pick = candidates.sample(1, random_state=seed)
            selected.append(pick)
            if len(selected) >= n_images:
                break

    # Fill remaining from different identities
    if selected:
        already = pd.concat(selected)["image_id"].values
        remaining = df[~df["image_id"].isin(already)]
    else:
        remaining = df

    n_remaining = n_images - len(selected)
    if n_remaining > 0 and len(remaining) > 0:
        # Try to pick from different identities
        if "identity" in remaining.columns and remaining["identity"].notna().any():
            by_id = remaining.groupby("identity", group_keys=False).apply(
                lambda g: g.sample(1, random_state=seed)
            )
            extras = by_id.sample(min(n_remaining, len(by_id)), random_state=seed)
        else:
            extras = remaining.sample(
                min(n_remaining, len(remaining)), random_state=seed
            )
        selected.append(extras)

    if not selected:
        return pd.DataFrame(columns=["image_id", "path"])

    result = pd.concat(selected).head(n_images).reset_index(drop=True)

    # Return only columns that exist
    cols = ["image_id", "path"]
    for c in ["identity", "orientation"]:
        if c in result.columns:
            cols.append(c)
    return result[cols].copy()
