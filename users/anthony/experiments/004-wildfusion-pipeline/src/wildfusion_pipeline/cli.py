"""WildFusion clustering pipeline for AnimalCLEF2026."""

import typer
import numpy as np
import pandas as pd
import timm
from pathlib import Path
import torchvision.transforms as T
from wildlife_tools.data import WildlifeDataset
from wildlife_tools.features import (
    DeepFeatures,
    SuperPointExtractor,
    DiskExtractor,
    AlikedExtractor,
    SiftExtractor,
)
from wildlife_tools.similarity import (
    CosineSimilarity,
    SimilarityPipeline,
    WildFusion,
    MatchLightGlue,
    CollectCounts,
)
from wildlife_tools.similarity.calibration import IsotonicCalibration
from hdbscan import HDBSCAN

app = typer.Typer()

SPECIES_WITH_TRAIN = {"SeaTurtleID2022", "SalamanderID2025", "LynxID2025"}


# --- pipeline builders ---


def _global_pipeline(calibration=None):
    """MegaDescriptor-L-384 global cosine pipeline."""
    model = timm.create_model(
        "hf-hub:BVRA/MegaDescriptor-L-384", num_classes=0, pretrained=True
    )
    transform = T.Compose(
        [
            T.Resize((384, 384)),
            T.ToTensor(),
            T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    extractor = DeepFeatures(model, device="cuda", batch_size=256)
    return SimilarityPipeline(CosineSimilarity(), extractor, calibration, transform)


def _local_pipeline(extractor_cls, features_key, calibration=None, mu=0.5):
    """Local feature + LightGlue pipeline."""
    extractor = extractor_cls(
        max_num_keypoints=512,
        force_num_keypoints=True,
        detection_threshold=0.0,
    )
    transform = T.Compose([T.Resize((512, 512)), T.ToTensor()])
    matcher = MatchLightGlue(
        features=features_key,
        device="cuda",
        batch_size=256,
        init_threshold=0.0,
        collector=CollectCounts(thresholds=(mu,)),
    )
    return SimilarityPipeline(matcher, extractor, calibration, transform)


def build_fusion(has_train: bool):
    """Build full WildFusion: global priority + calibrated global+local pipelines."""
    cal = IsotonicCalibration if has_train else lambda: None
    priority = _global_pipeline(calibration=None)
    calibrated = [
        _global_pipeline(cal()),
        _local_pipeline(SuperPointExtractor, "superpoint", cal()),
        _local_pipeline(DiskExtractor, "disk", cal()),
        _local_pipeline(AlikedExtractor, "aliked", cal()),
        _local_pipeline(SiftExtractor, "sift", cal()),
    ]
    return WildFusion(calibrated_pipelines=calibrated, priority_pipeline=priority)


# --- gallery matching ---


def gallery_match(sim_test_db, db_identities, threshold=0.5):
    """Assign test images to known identities via gallery matching.

    Args:
        sim_test_db: [n_test, n_db] similarity matrix (test vs database).
        db_identities: array of identity labels for each database image.
        threshold: minimum calibrated score to accept a match.

    Returns:
        matched_labels: dict mapping test index -> identity string.
        unmatched_indices: array of test indices with no confident match.
    """
    best_idx = np.argmax(sim_test_db, axis=1)
    best_score = sim_test_db[np.arange(len(sim_test_db)), best_idx]

    matched_labels = {}
    unmatched = []
    for i in range(len(sim_test_db)):
        if best_score[i] >= threshold:
            matched_labels[i] = str(db_identities[best_idx[i]])
        else:
            unmatched.append(i)
    return matched_labels, np.array(unmatched)


# --- clustering ---


def cluster_similarity(sim, min_cluster_size=2):
    """HDBSCAN clustering from a similarity matrix."""
    sim_clipped = np.clip(sim, 0, None)
    mx = sim_clipped.max()
    if mx == 0:
        return np.arange(len(sim))
    dist = (mx - sim_clipped) / mx
    np.fill_diagonal(dist, 0.0)
    labels = HDBSCAN(
        metric="precomputed",
        min_cluster_size=min_cluster_size,
        allow_single_cluster=True,
    ).fit_predict(dist)
    # assign singleton clusters to noise points
    neg = np.where(labels == -1)[0]
    next_label = labels.max() + 1 if labels.max() >= 0 else 0
    labels[neg] = np.arange(next_label, next_label + len(neg))
    return labels


# --- data loading ---


def load_datasets(root, metadata, species):
    """Load test dataset and optionally train/val/database datasets.

    Returns:
        ds_test: test dataset (no labels).
        ds_val: validation split for calibration fitting (labeled), or None.
        ds_cal: calibration training split (labeled), or None.
        ds_db: full training set as identity database (labeled), or None.
    """
    sp_meta = metadata[metadata["dataset"] == species]
    test_df = sp_meta[sp_meta["split"] == "test"].copy()
    ds_test = WildlifeDataset(test_df, root, load_label=False)

    if species not in SPECIES_WITH_TRAIN:
        return ds_test, None, None, None

    train_df = sp_meta[sp_meta["split"] == "train"].copy()
    if train_df.empty:
        return ds_test, None, None, None

    # full training set as database for gallery matching
    ds_db = WildlifeDataset(train_df, root)

    # split train 80/20 by identity for calibration (val) and calibration training
    identities = train_df["identity"].unique()
    rng = np.random.default_rng(42)
    rng.shuffle(identities)
    split = int(0.8 * len(identities))
    cal_ids, val_ids = identities[:split], identities[split:]
    ds_cal = WildlifeDataset(train_df[train_df["identity"].isin(cal_ids)].copy(), root)
    ds_val = WildlifeDataset(train_df[train_df["identity"].isin(val_ids)].copy(), root)
    return ds_test, ds_val, ds_cal, ds_db


# --- CLI ---


@app.command()
def run(
    root: Path = typer.Argument(
        ..., help="Path to competition data root (contains metadata.csv)"
    ),
    output: Path = typer.Option(Path("artifacts"), help="Output directory for results"),
    threshold: float = typer.Option(
        0.5, help="Gallery matching threshold (calibrated score)"
    ),
):
    """End-to-end: load data -> WildFusion -> gallery match + cluster -> submission.csv"""
    output.mkdir(parents=True, exist_ok=True)
    metadata = pd.read_csv(root / "metadata.csv")
    all_results = []

    for species in sorted(metadata["dataset"].unique()):
        typer.echo(f"\n=== Processing {species} ===")

        has_train = species in SPECIES_WITH_TRAIN
        fusion = build_fusion(has_train)
        ds_test, ds_val, ds_cal, ds_db = load_datasets(str(root), metadata, species)
        image_ids = ds_test.metadata["image_id"].values

        if has_train and ds_val is not None:
            # --- calibrate ---
            typer.echo(f"  Fitting calibration ({len(ds_cal)} cal, {len(ds_val)} val)")
            fusion.fit_calibration(ds_val, ds_cal)

            # --- gallery matching ---
            typer.echo(f"  Gallery matching against {len(ds_db)} database images...")
            sim_test_db = fusion(ds_test, ds_db)
            np.save(output / f"{species}_sim_test_db.npy", sim_test_db)

            db_identities = ds_db.metadata["identity"].values
            matched, unmatched_idx = gallery_match(
                sim_test_db, db_identities, threshold
            )
            typer.echo(f"  Matched {len(matched)}/{len(image_ids)} to known identities")

            # assign matched test images to their database identity
            for i, identity in matched.items():
                all_results.append(
                    {
                        "image_id": image_ids[i],
                        "cluster": f"cluster_{species}_{identity}",
                    }
                )

            # --- cluster unmatched ---
            if len(unmatched_idx) > 0:
                typer.echo(f"  Clustering {len(unmatched_idx)} unmatched images...")
                sim_unmatched = fusion(
                    WildlifeDataset(
                        ds_test.metadata.iloc[unmatched_idx].copy(),
                        str(root),
                        load_label=False,
                    ),
                    WildlifeDataset(
                        ds_test.metadata.iloc[unmatched_idx].copy(),
                        str(root),
                        load_label=False,
                    ),
                )
                labels = cluster_similarity(sim_unmatched)
                # offset cluster labels to avoid collisions with database identities
                for j, idx in enumerate(unmatched_idx):
                    all_results.append(
                        {
                            "image_id": image_ids[idx],
                            "cluster": f"cluster_{species}_new_{labels[j]}",
                        }
                    )
                n_clusters = len(set(labels))
                typer.echo(f"  Found {n_clusters} new-individual clusters")
            else:
                typer.echo("  All test images matched to known identities")
        else:
            # --- pure clustering (no database) ---
            typer.echo(
                f"  No training data — pure clustering for {len(ds_test)} images"
            )
            sim = fusion(ds_test, ds_test)
            np.save(output / f"{species}_similarity.npy", sim)

            labels = cluster_similarity(sim)
            n_clusters = len(set(labels))
            typer.echo(f"  Found {n_clusters} clusters")

            for img_id, label in zip(image_ids, labels):
                all_results.append(
                    {
                        "image_id": img_id,
                        "cluster": f"cluster_{species}_{label}",
                    }
                )

    df_out = pd.DataFrame(all_results)
    df_out.to_csv(output / "submission.csv", index=False)
    typer.echo(f"\nSubmission saved: {output / 'submission.csv'} ({len(df_out)} rows)")


def main():
    app()
