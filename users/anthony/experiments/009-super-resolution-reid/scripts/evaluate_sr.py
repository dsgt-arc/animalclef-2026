"""Evaluate super-resolution impact on re-ID embeddings.

Compares original vs SR-enhanced embeddings using:
  - Rank-1/5 retrieval accuracy (train query vs gallery)
  - ARI via HDBSCAN clustering
  - Identity confusion rate (how often SR flips nearest-neighbor identity)
  - Per-resolution-bucket breakdown
"""

from pathlib import Path

import hdbscan
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics.pairwise import cosine_similarity
from typer import Argument, Option, Typer

app = Typer()

RESOLUTION_BUCKETS = [
    (0, 64, "<64px"),
    (64, 128, "64-128px"),
    (128, 256, "128-256px"),
    (256, 512, "256-512px"),
    (512, float("inf"), "512px+"),
]


def rank_accuracy(query_emb, gallery_emb, query_ids, gallery_ids, k=5):
    """Compute Rank-1 and Rank-k retrieval accuracy."""
    sim = cosine_similarity(query_emb, gallery_emb)
    top_k_indices = np.argsort(-sim, axis=1)[:, :k]

    rank1_correct = 0
    rankk_correct = 0
    for i in range(len(query_ids)):
        nn_ids = [gallery_ids[j] for j in top_k_indices[i]]
        if nn_ids[0] == query_ids[i]:
            rank1_correct += 1
        if query_ids[i] in nn_ids:
            rankk_correct += 1

    n = len(query_ids)
    return rank1_correct / n if n > 0 else 0, rankk_correct / n if n > 0 else 0


def cluster_and_ari(embeddings, true_labels, min_cluster_size=5):
    """Run HDBSCAN clustering and compute ARI."""
    sim = cosine_similarity(embeddings)
    distance = 1 - sim
    np.fill_diagonal(distance, 0)
    distance = np.clip(distance, 0, None).astype(np.float64)

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        metric="precomputed",
    )
    cluster_labels = clusterer.fit_predict(distance)
    ari = adjusted_rand_score(true_labels, cluster_labels)
    n_clusters = len(set(cluster_labels) - {-1})
    n_noise = (cluster_labels == -1).sum()
    return ari, n_clusters, n_noise


def identity_confusion(original_emb, sr_emb, gallery_emb, query_ids, gallery_ids):
    """Compute how often SR changes the nearest-neighbor identity.

    Returns (beneficial_changes, harmful_changes, total_changes).
    """
    orig_sim = cosine_similarity(original_emb, gallery_emb)
    sr_sim = cosine_similarity(sr_emb, gallery_emb)

    orig_nn = np.argmax(orig_sim, axis=1)
    sr_nn = np.argmax(sr_sim, axis=1)

    beneficial = 0
    harmful = 0
    total_changed = 0
    for i in range(len(query_ids)):
        orig_id = gallery_ids[orig_nn[i]]
        sr_id = gallery_ids[sr_nn[i]]
        true_id = query_ids[i]

        if orig_id != sr_id:
            total_changed += 1
            if orig_id != true_id and sr_id == true_id:
                beneficial += 1
            elif orig_id == true_id and sr_id != true_id:
                harmful += 1

    return beneficial, harmful, total_changed


def evaluate_species(
    species: str,
    embeddings_dir: Path,
    resolution_stats: pd.DataFrame,
    meta: pd.DataFrame,
) -> list[str]:
    """Evaluate SR impact for one species. Returns markdown lines."""
    orig_path = embeddings_dir / f"{species}_original.npz"
    sr_path = embeddings_dir / f"{species}_sr.npz"

    if not orig_path.exists():
        return [f"### {species}\n", "No embeddings found.\n"]

    orig = np.load(orig_path, allow_pickle=True)
    orig_emb = orig["embeddings"]
    image_ids = orig["image_ids"]
    splits = orig["splits"]

    has_sr = sr_path.exists()
    sr_emb = np.load(sr_path, allow_pickle=True)["embeddings"] if has_sr else None

    # Get identity labels from metadata
    id_lookup = dict(zip(meta["image_id"], meta["identity"]))
    res_lookup = dict(
        zip(resolution_stats["image_id"], resolution_stats["shorter_side"])
    )

    # Split into train (with labels) and test
    train_mask = splits == "train"
    test_mask = splits == "test"

    train_ids_arr = image_ids[train_mask]
    train_labels = [id_lookup.get(iid, "unknown") for iid in train_ids_arr]
    train_emb_orig = orig_emb[train_mask]
    train_emb_sr = sr_emb[train_mask] if has_sr else None

    lines = [f"### {species}\n"]
    lines.append(
        f"- Total images: {len(image_ids)} (train: {train_mask.sum()}, test: {test_mask.sum()})"
    )
    if has_sr:
        lines.append("- SR embeddings available: yes\n")
    else:
        lines.append("- SR embeddings available: no\n")

    # Only evaluate on train split where we have labels
    if train_mask.sum() < 10:
        lines.append("Insufficient train images for evaluation.\n")
        return lines

    # Query/gallery split: use 20% as query, 80% as gallery
    # Ensure at least one image per identity in gallery
    unique_labels = list(set(train_labels))
    rng = np.random.RandomState(42)

    gallery_mask = np.zeros(len(train_labels), dtype=bool)
    query_mask = np.zeros(len(train_labels), dtype=bool)

    # First pass: one image per identity goes to gallery
    for label in unique_labels:
        idxs = [i for i, lbl in enumerate(train_labels) if lbl == label]
        gallery_idx = rng.choice(idxs)
        gallery_mask[gallery_idx] = True

    # Second pass: remaining images — 20% query, rest gallery
    remaining = ~gallery_mask
    remaining_idxs = np.where(remaining)[0]
    rng.shuffle(remaining_idxs)
    n_query = max(1, len(remaining_idxs) // 5)
    query_mask[remaining_idxs[:n_query]] = True
    gallery_mask[remaining_idxs[n_query:]] = True

    query_labels = [train_labels[i] for i in range(len(train_labels)) if query_mask[i]]
    gallery_labels = [
        train_labels[i] for i in range(len(train_labels)) if gallery_mask[i]
    ]

    query_orig = train_emb_orig[query_mask]
    gallery_orig = train_emb_orig[gallery_mask]

    # --- Retrieval metrics (original) ---
    r1_orig, r5_orig = rank_accuracy(
        query_orig, gallery_orig, query_labels, gallery_labels
    )

    lines.append("#### Retrieval Metrics\n")
    lines.append("| Variant | Rank-1 | Rank-5 |")
    lines.append("|---------|--------|--------|")
    lines.append(f"| Original | {r1_orig:.3f} | {r5_orig:.3f} |")

    if has_sr:
        query_sr = train_emb_sr[query_mask]
        gallery_sr = train_emb_sr[gallery_mask]
        r1_sr, r5_sr = rank_accuracy(query_sr, gallery_sr, query_labels, gallery_labels)
        lines.append(f"| SR-enhanced | {r1_sr:.3f} | {r5_sr:.3f} |")
        lines.append(f"\nRank-1 delta: {r1_sr - r1_orig:+.3f}")

    # --- ARI (HDBSCAN on train) ---
    lines.append("\n#### Clustering (HDBSCAN on train split)\n")
    lines.append("| Variant | ARI | Clusters | Noise |")
    lines.append("|---------|-----|----------|-------|")

    ari_orig, n_clust_orig, n_noise_orig = cluster_and_ari(train_emb_orig, train_labels)
    lines.append(f"| Original | {ari_orig:.3f} | {n_clust_orig} | {n_noise_orig} |")

    if has_sr:
        ari_sr, n_clust_sr, n_noise_sr = cluster_and_ari(train_emb_sr, train_labels)
        lines.append(f"| SR-enhanced | {ari_sr:.3f} | {n_clust_sr} | {n_noise_sr} |")
        lines.append(f"\nARI delta: {ari_sr - ari_orig:+.3f}")

    # --- Identity confusion ---
    if has_sr:
        lines.append("\n#### Identity Confusion\n")
        beneficial, harmful, changed = identity_confusion(
            query_orig, query_sr, gallery_orig, query_labels, gallery_labels
        )
        n_query = len(query_labels)
        lines.append(
            f"- Queries where NN identity changed: {changed}/{n_query} ({changed / n_query * 100:.1f}%)"
        )
        lines.append(f"- Beneficial (wrong→correct): {beneficial}")
        lines.append(f"- Harmful (correct→wrong): {harmful}")
        if changed > 0:
            lines.append(
                f"- Net: {beneficial - harmful:+d} ({(beneficial - harmful) / n_query * 100:+.1f}%)"
            )

    # --- Per-bucket breakdown ---
    lines.append("\n#### Per-Resolution-Bucket Retrieval (Rank-1)\n")
    lines.append("| Bucket | N (query) | Original | SR | Delta |")
    lines.append("|--------|-----------|----------|-----|-------|")

    query_image_ids = train_ids_arr[query_mask]
    for low, high, label in RESOLUTION_BUCKETS:
        bucket_mask = np.array(
            [low <= res_lookup.get(iid, 999) < high for iid in query_image_ids]
        )
        n_bucket = bucket_mask.sum()
        if n_bucket < 3:
            continue

        q_orig_b = query_orig[bucket_mask]
        q_labels_b = [
            query_labels[i] for i in range(len(query_labels)) if bucket_mask[i]
        ]
        r1_b, _ = rank_accuracy(q_orig_b, gallery_orig, q_labels_b, gallery_labels)

        if has_sr:
            q_sr_b = query_sr[bucket_mask]
            r1_sr_b, _ = rank_accuracy(q_sr_b, gallery_orig, q_labels_b, gallery_labels)
            lines.append(
                f"| {label} | {n_bucket} | {r1_b:.3f} | {r1_sr_b:.3f} | {r1_sr_b - r1_b:+.3f} |"
            )
        else:
            lines.append(f"| {label} | {n_bucket} | {r1_b:.3f} | — | — |")

    lines.append("")
    return lines


@app.command()
def main(
    data_root: Path = Argument(..., help="Path to animal-clef-2026 data root"),
    embeddings_dir: Path = Option("artifacts/embeddings", help="Embeddings directory"),
    resolution_stats: Path = Option(
        "artifacts/resolution-profile/resolution_stats.csv",
        help="Resolution stats CSV",
    ),
    output: Path = Option("results.md", help="Output results file"),
):
    """Evaluate SR impact on re-ID for SeaTurtleID2022 and LynxID2025."""
    meta = pd.read_csv(data_root / "metadata.csv")
    stats = pd.read_csv(resolution_stats)

    lines = [
        "# 009 Super-Resolution for Re-ID — Results\n",
        f"**Generated**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}\n",
        "## Overview\n",
        "Two-track evaluation:",
        "- **Track A (SeaTurtleID2022)**: resolution recovery for sub-128px images",
        "- **Track B (LynxID2025)**: quality enhancement for noisy camera trap images\n",
    ]

    for species in ["SeaTurtleID2022", "LynxID2025"]:
        species_lines = evaluate_species(species, embeddings_dir, stats, meta)
        lines.extend(species_lines)

    output.write_text("\n".join(lines) + "\n")
    print(f"\nResults written to {output}")


if __name__ == "__main__":
    app()
