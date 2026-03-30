from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = ("image_id", "cluster")


def _load_submission(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    if df["image_id"].duplicated().any():
        dupes = df.loc[df["image_id"].duplicated(), "image_id"].head(10).tolist()
        raise ValueError(f"{path} has duplicate image_id values: {dupes}")
    return df.copy()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Merge one species-specific partial submission into a full baseline submission "
            "by replacing only cluster labels that belong to the target dataset."
        )
    )
    parser.add_argument("--base-submission", required=True, help="Full baseline submission CSV")
    parser.add_argument("--species-submission", required=True, help="Partial species-only submission CSV")
    parser.add_argument("--output", required=True, help="Output merged submission CSV")
    parser.add_argument(
        "--dataset-name",
        default="SalamanderID2025",
        help="Dataset name prefix to replace, e.g. SalamanderID2025",
    )
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    base_path = Path(args.base_submission).expanduser()
    species_path = Path(args.species_submission).expanduser()
    output_path = Path(args.output).expanduser()
    dataset_name = str(args.dataset_name).strip()
    prefix = f"cluster_{dataset_name}_"

    base_df = _load_submission(base_path)
    species_df = _load_submission(species_path)

    base_ids = set(base_df["image_id"].astype(str).tolist())
    species_ids = set(species_df["image_id"].astype(str).tolist())
    if base_ids != species_ids:
        missing_in_species = sorted(base_ids - species_ids)[:10]
        missing_in_base = sorted(species_ids - base_ids)[:10]
        raise ValueError(
            "Submission image_id sets differ. "
            f"Missing in species submission: {missing_in_species}; "
            f"missing in base submission: {missing_in_base}"
        )

    if (base_df["cluster"].astype(str) == "cluster_error_0").any():
        raise ValueError(
            "Base submission contains cluster_error_0 rows. "
            "Use a full benchmark submission as the baseline input."
        )

    species_cluster = species_df["cluster"].astype(str)
    replace_mask = species_cluster.str.startswith(prefix)
    replace_count = int(replace_mask.sum())
    if replace_count == 0:
        raise ValueError(
            f"No rows in {species_path} matched the dataset prefix '{prefix}'."
        )

    unexpected_mask = (~replace_mask) & (species_cluster != "cluster_error_0")
    if unexpected_mask.any():
        examples = species_df.loc[unexpected_mask, "cluster"].head(10).tolist()
        raise ValueError(
            "Species submission contains non-target, non-placeholder predictions. "
            f"Examples: {examples}"
        )

    replace_df = species_df.loc[replace_mask, ["image_id", "cluster"]].copy()
    replace_map = dict(
        zip(
            replace_df["image_id"].astype(str).tolist(),
            replace_df["cluster"].astype(str).tolist(),
        )
    )

    out_df = base_df.copy()
    out_ids = out_df["image_id"].astype(str)
    out_replace_mask = out_ids.isin(replace_map)
    if int(out_replace_mask.sum()) != replace_count:
        raise ValueError(
            "Merged replacement count does not match species prediction count. "
            f"expected={replace_count} found_in_base={int(out_replace_mask.sum())}"
        )

    out_df.loc[out_replace_mask, "cluster"] = out_ids.loc[out_replace_mask].map(replace_map)

    if out_df["cluster"].isna().any():
        raise ValueError("Merged submission contains missing cluster labels.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False)

    print(f"Base rows: {len(base_df)}")
    print(f"Replaced {replace_count} {dataset_name} rows")
    print(f"Wrote merged submission: {output_path}")


if __name__ == "__main__":
    main()
