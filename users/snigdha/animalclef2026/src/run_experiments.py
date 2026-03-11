#!/usr/bin/env python3
"""
AnimalCLEF 2026 Experiment Grid Runner
Implements E0–E8 from the baseline spec:
  E0  Mega, no TTA
  E1  Miew, no TTA
  E2  Mega + Hflip
  E3  Mega + Hflip + Vflip
  E4  Mega + TTA4 (orig, Hflip, Vflip, H+Vflip)
  E5  Miew + Hflip
  E6  Miew + Hflip + Vflip
  E7  Miew + TTA4
  E8  Starter Mixed Baseline (Mega or Miew per species as in starter notebook)

Protocol per species:
  - 5-fold GroupKFold (groups = identity) on the training split
  - Per outer fold: nested inner 3-fold GroupKFold eps tuning on outer-train
  - DBSCAN on cosine-distance matrix (min_samples=2, metric=precomputed)
  - ARI + cluster diagnostics + pairwise errors + retrieval metrics

Usage:
  python src/run_experiments.py \
    --data-dir /storage/home/hcoda1/4/spalamari3/scratch/AnimalCLEF2026 \
    --metadata metadata.csv \
    --out-csv results/experiment_results.csv \
    --cache-dir results/embedding_cache \
    --experiments E0 E1 E2 E3 E4 E5 E6 E7 E8 \
    --device cuda
"""
import argparse
import hashlib
import json
import os
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image
from sklearn.cluster import DBSCAN
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import GroupKFold
from tqdm import tqdm
import timm
from transformers import AutoModel

# ---------------------------------------------------------------------------
# Model configs
# ---------------------------------------------------------------------------
MODEL_CONFIGS = {
    "mega": {
        "hf_id": "hf-hub:BVRA/MegaDescriptor-L-384",
        "input_size": 384,
        "mean": (0.5, 0.5, 0.5),
        "std":  (0.5, 0.5, 0.5),
    },
    "miew": {
        "hf_id": "conservationxlabs/miewid-msv3",
        "input_size": 440,
        "mean": (0.485, 0.456, 0.406),
        "std":  (0.229, 0.224, 0.225),
    },
}

# Starter notebook species→model mapping (E8)
# Updated to match actual species column values in metadata.csv and reflect
# empirically best model per species from E0/E1 results:
#   lynx           → miew  (E1 ARI 0.254 vs E0 0.086)
#   loggerhead turtle → mega (E0 ARI 0.856 vs E1 0.718)
#   SalamanderID2025  → miew (E1 ARI 0.103 vs E0 0.088)
STARTER_SPECIES_MODEL = {
    "lynx":               "miew",
    "loggerhead turtle":  "mega",
    "SalamanderID2025":   "miew",
    "TexasHornedLizards": "mega",
}

# Experiment definitions: (model_key, tta_mode, crop_mode)
# crop_mode "orientation" applies an orientation-conditioned centre-crop
# (flank region for left/right views; full image for front/back/unknown)
EXPERIMENTS = {
    "E0":      ("mega", "none",        "none"),
    "E1":      ("miew", "none",        "none"),
    "E2":      ("mega", "hflip",       "none"),
    "E3":      ("mega", "hflip_vflip", "none"),
    "E4":      ("mega", "tta4",        "none"),
    "E5":      ("miew", "hflip",       "none"),
    "E6":      ("miew", "hflip_vflip", "none"),
    "E7":      ("miew", "tta4",        "none"),
    "E8":      ("mixed", "none",       "none"),  # per-species model
    "E0_crop":    ("mega", "none", "orientation"),
    "E1_crop":    ("miew", "none", "orientation"),
    "E_torso":    ("miew", "none", "torso"),       # centre-60% torso crop (lynx-only)
    "E_multicrop": ("miew", "none", "multicrop"),  # ensemble: full + torso + orientation (lynx-only)
}

EPS_GRID = np.linspace(0.05, 0.9, 100)  # cosine-distance range [0, 2] but animal imgs cluster tightly


# ---------------------------------------------------------------------------
# Transform helpers
# ---------------------------------------------------------------------------
def make_transform(mean, std, img_size):
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ])


def get_tta_views(img: Image.Image):
    """Returns dict of view_name -> PIL image for all TTA variants."""
    h = img.transpose(Image.FLIP_LEFT_RIGHT)
    v = img.transpose(Image.FLIP_TOP_BOTTOM)
    hv = h.transpose(Image.FLIP_TOP_BOTTOM)
    return {"orig": img, "hflip": h, "vflip": v, "hvflip": hv}


def crop_image_by_orientation(img: Image.Image, orientation: str) -> Image.Image:
    """Orientation-conditioned crop to focus on the discriminative flank region.

    For left/right views: crop the central horizontal band
      rows 20%–80%, cols 15%–85%  →  drops head, tail, legs, background edges
      and keeps the spotted flank/torso where pelage patterns live.
    For front/back/unknown: return the full image unchanged.
    """
    orientation = (orientation or "unknown").lower().strip()
    if orientation in ("left", "right"):
        w, h = img.size
        left   = int(0.15 * w)
        top    = int(0.20 * h)
        right  = int(0.85 * w)
        bottom = int(0.80 * h)
        return img.crop((left, top, right, bottom))
    return img


def crop_image_torso(img: Image.Image) -> Image.Image:
    """Centre 60%×60% crop focusing on the torso/spot-pattern region.

    Removes background edges, head, tail, and limbs without needing
    orientation metadata.  Implements the 'Torso Crop Heuristic' from
    the lynx bounding-box experiment plan.
    """
    w, h = img.size
    left   = int(0.20 * w)
    top    = int(0.20 * h)
    right  = int(0.80 * w)
    bottom = int(0.80 * h)
    return img.crop((left, top, right, bottom))


TTA_VIEW_SETS = {
    "none":        ["orig"],
    "hflip":       ["orig", "hflip"],
    "hflip_vflip": ["orig", "hflip", "vflip"],
    "tta4":        ["orig", "hflip", "vflip", "hvflip"],
}


# ---------------------------------------------------------------------------
# Model loading (cached in-process)
# ---------------------------------------------------------------------------
_model_cache: dict = {}


def load_model(model_key: str, device: str):
    if model_key in _model_cache:
        return _model_cache[model_key]
    cfg = MODEL_CONFIGS[model_key]
    print(f"  Loading model {model_key} ({cfg['hf_id']})...")
    if model_key == "miew":
        # MiewID uses a custom transformers AutoModel, not timm
        m = AutoModel.from_pretrained(cfg["hf_id"], trust_remote_code=True)
    else:
        m = timm.create_model(cfg["hf_id"], pretrained=True, num_classes=0)
    m.eval().to(device)
    _model_cache[model_key] = m
    return m


# ---------------------------------------------------------------------------
# Embedding extraction with TTA + L2 normalise → mean → L2 normalise
# ---------------------------------------------------------------------------
@torch.no_grad()
def extract_embeddings(
    model_key: str,
    img_paths: list,
    tta_mode: str,
    device: str,
    batch_size: int = 32,
    orientations: list = None,
    crop_mode: str = "none",
) -> np.ndarray:
    cfg = MODEL_CONFIGS[model_key]
    tfm = make_transform(cfg["mean"], cfg["std"], cfg["input_size"])
    view_names = TTA_VIEW_SETS[tta_mode]
    model = load_model(model_key, device)

    all_view_embs = {v: [] for v in view_names}

    for i in tqdm(range(0, len(img_paths), batch_size), desc=f"  embed {model_key}/{tta_mode}/{crop_mode}", leave=False):
        batch_paths = img_paths[i : i + batch_size]
        for v in view_names:
            imgs = []
            for j, p in enumerate(batch_paths):
                img = Image.open(p).convert("RGB")
                if crop_mode == "orientation" and orientations is not None:
                    img = crop_image_by_orientation(img, orientations[i + j])
                elif crop_mode == "torso":
                    img = crop_image_torso(img)
                # "multicrop" is handled separately below; skip here
                views = get_tta_views(img)
                imgs.append(tfm(views[v]))
            x = torch.stack(imgs).to(device)
            out = model(x)
            # MiewID returns a dict with 'embeddings'; timm returns a tensor
            if isinstance(out, dict):
                feat = out["embeddings"].cpu().float().numpy()
            elif hasattr(out, "last_hidden_state"):
                feat = out.last_hidden_state[:, 0].cpu().float().numpy()
            else:
                feat = out.cpu().float().numpy()
            all_view_embs[v].append(feat)

    # Concatenate batches per view
    view_arrays = {v: np.vstack(all_view_embs[v]) for v in view_names}

    if len(view_names) == 1:
        embs = view_arrays["orig"]
    else:
        # TTA pooling: L2-norm each view → mean pool → L2-norm again
        normed = []
        for v in view_names:
            e = view_arrays[v]
            e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-12)
            normed.append(e)
        embs = np.mean(normed, axis=0)

    # Final L2 normalisation
    embs = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-12)
    return embs.astype(np.float32)


# ---------------------------------------------------------------------------
# Disk embedding cache
# ---------------------------------------------------------------------------
def _cache_key(model_key, tta_mode, img_paths, crop_mode="none"):
    h = hashlib.sha1()
    h.update(f"{model_key}_{tta_mode}_{crop_mode}".encode())
    for p in img_paths[:20]:
        h.update(str(p).encode())
    h.update(str(len(img_paths)).encode())
    return h.hexdigest()[:16]


def get_embeddings_cached(
    model_key: str,
    img_paths: list,
    tta_mode: str,
    device: str,
    cache_dir: Path,
    batch_size: int = 32,
    orientations: list = None,
    crop_mode: str = "none",
) -> np.ndarray:
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = _cache_key(model_key, tta_mode, img_paths, crop_mode)
    cache_file = cache_dir / f"{model_key}_{tta_mode}_{crop_mode}_{key}.npy"
    if cache_file.exists():
        return np.load(cache_file)

    if crop_mode == "multicrop":
        # Ensemble: average embeddings from full image, torso crop, and
        # orientation-conditioned crop (Exp 4 from lynx spotting plan).
        parts = []
        for cm in ("none", "torso", "orientation"):
            e = extract_embeddings(model_key, img_paths, tta_mode, device,
                                   batch_size, orientations, cm)
            # each row already L2-normalised inside extract_embeddings
            parts.append(e)
        embs_sum = sum(parts)
        norms = np.linalg.norm(embs_sum, axis=1, keepdims=True).clip(min=1e-8)
        embs = (embs_sum / norms).astype(np.float32)
    else:
        embs = extract_embeddings(model_key, img_paths, tta_mode, device,
                                  batch_size, orientations, crop_mode)

    np.save(cache_file, embs)
    return embs


# ---------------------------------------------------------------------------
# Cosine distance matrix
# ---------------------------------------------------------------------------
def cosine_dist_matrix(embs: np.ndarray) -> np.ndarray:
    # embs already L2-normalised
    sim = embs @ embs.T
    dist = np.clip(1.0 - sim, 0.0, 2.0).astype(np.float64)
    return dist


# ---------------------------------------------------------------------------
# DBSCAN clustering
# ---------------------------------------------------------------------------
def run_dbscan(dist_matrix: np.ndarray, eps: float) -> np.ndarray:
    db = DBSCAN(eps=eps, min_samples=2, metric="precomputed", n_jobs=-1)
    labels = db.fit_predict(dist_matrix)
    # Singletons (label == -1) get unique negative labels → treat as own cluster for ARI
    # We turn them into unique positive labels beyond max for cluster counting
    next_label = labels.max() + 1 if labels.max() >= 0 else 0
    for i in range(len(labels)):
        if labels[i] == -1:
            labels[i] = next_label
            next_label += 1
    return labels


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def compute_ari(labels_true, labels_pred):
    return adjusted_rand_score(labels_true, labels_pred)


def cluster_diagnostics(labels_pred: np.ndarray):
    unique, counts = np.unique(labels_pred, return_counts=True)
    n_clusters = len(unique)
    singleton_rate = float((counts == 1).sum()) / max(n_clusters, 1)
    return {
        "n_clusters": n_clusters,
        "singleton_rate": singleton_rate,
        "min_cluster_size": int(counts.min()),
        "median_cluster_size": float(np.median(counts)),
        "max_cluster_size": int(counts.max()),
    }


def pairwise_errors(labels_true, labels_pred):
    """
    merge_error_rate: fraction of predicted clusters that contain >1 identity
    split_error_rate: fraction of true identities that are split across >1 predicted cluster
    """
    labels_true = np.asarray(labels_true)
    labels_pred = np.asarray(labels_pred)

    # Merge errors: pred cluster has multiple true IDs
    pred_clusters = {}
    for t, p in zip(labels_true, labels_pred):
        pred_clusters.setdefault(p, set()).add(t)
    merged = sum(1 for s in pred_clusters.values() if len(s) > 1)
    merge_rate = merged / max(len(pred_clusters), 1)

    # Split errors: true identity spread across multiple pred clusters
    true_clusters = {}
    for t, p in zip(labels_true, labels_pred):
        true_clusters.setdefault(t, set()).add(p)
    split = sum(1 for s in true_clusters.values() if len(s) > 1)
    split_rate = split / max(len(true_clusters), 1)

    return {"merge_error_rate": merge_rate, "split_error_rate": split_rate}


def retrieval_metrics(embs: np.ndarray, labels_true, ks=(1, 5, 10)):
    """Compute Recall@k and mAP on the val set using cosine similarity."""
    labels_true = np.asarray(labels_true)
    n = len(embs)
    # similarity matrix (already L2 normed)
    sim = embs @ embs.T
    np.fill_diagonal(sim, -1.0)

    recall = {k: 0.0 for k in ks}
    ap_sum = 0.0

    for i in range(n):
        sorted_idx = np.argsort(sim[i])[::-1]
        sorted_idx = sorted_idx[sorted_idx != i]  # exclude self
        sorted_labels = labels_true[sorted_idx]
        relevant = sorted_labels == labels_true[i]

        # Recall@k
        for k in ks:
            if relevant[:k].any():
                recall[k] += 1.0

        # Average Precision
        cumrel = np.cumsum(relevant)
        positions = np.arange(1, n)
        if relevant.any():
            prec_at_k = cumrel[relevant] / positions[relevant]
            ap_sum += prec_at_k.mean()

    return {
        **{f"Recall@{k}": recall[k] / n for k in ks},
        "mAP": ap_sum / n,
    }


# ---------------------------------------------------------------------------
# Nested eps tuning
# ---------------------------------------------------------------------------
def tune_eps_inner(embs_train, labels_train, n_inner=3, eps_grid=EPS_GRID):
    """Inner GroupKFold to select best eps from embs_train."""
    labels_arr = np.asarray(labels_train)
    groups = labels_arr  # group by identity

    # If too few identities for inner CV, fallback to default eps
    unique_ids = np.unique(groups)
    if len(unique_ids) < n_inner * 2:
        return float(np.median(eps_grid))

    inner_kf = GroupKFold(n_splits=n_inner)
    eps_scores = np.zeros(len(eps_grid))

    try:
        for inner_train_idx, inner_val_idx in inner_kf.split(embs_train, labels_arr, groups=groups):
            inner_val_embs = embs_train[inner_val_idx]
            inner_val_labels = labels_arr[inner_val_idx]
            if len(np.unique(inner_val_labels)) < 2:
                continue
            dist_val = cosine_dist_matrix(inner_val_embs)
            for j, eps in enumerate(eps_grid):
                pred = run_dbscan(dist_val, eps)
                eps_scores[j] += compute_ari(inner_val_labels, pred)
    except ValueError:
        return float(np.median(eps_grid))

    best_eps = float(eps_grid[np.argmax(eps_scores)])
    return best_eps


# ---------------------------------------------------------------------------
# Single (species, experiment, fold) evaluation
# ---------------------------------------------------------------------------
def evaluate_fold(
    embs_val: np.ndarray,
    labels_val,
    embs_train: np.ndarray,
    labels_train,
    eps_grid=EPS_GRID,
):
    labels_val_arr = np.asarray(labels_val)

    # Tune eps on inner folds of train
    eps_star = tune_eps_inner(embs_train, labels_train, eps_grid=eps_grid)

    dist_val = cosine_dist_matrix(embs_val)
    pred_labels = run_dbscan(dist_val, eps_star)

    ari = compute_ari(labels_val_arr, pred_labels)
    diag = cluster_diagnostics(pred_labels)
    pair_err = pairwise_errors(labels_val_arr, pred_labels)
    retr = retrieval_metrics(embs_val, labels_val_arr)

    # Oracle: best possible ARI on val (diagnostic, measured on val itself — data leak, but useful)
    ari_max_val = max(
        compute_ari(labels_val_arr, run_dbscan(dist_val, eps))
        for eps in eps_grid[::5]  # coarse sweep
    )

    return {
        "eps_selected": eps_star,
        "ARI_val": ari,
        "ARI_max_val": ari_max_val,
        **diag,
        **pair_err,
        **retr,
    }


# ---------------------------------------------------------------------------
# Run one experiment for one species
# ---------------------------------------------------------------------------
def run_species_experiment(
    exp_id: str,
    model_key: str,
    tta_mode: str,
    df_species: pd.DataFrame,
    data_root: Path,
    cache_dir: Path,
    device: str,
    n_outer: int = 5,
    batch_size: int = 32,
    crop_mode: str = "none",
) -> list[dict]:
    rows = []

    img_paths = [str(data_root / p) for p in df_species["path"].tolist()]
    labels = df_species["identity"].tolist()
    orientations = df_species["orientation"].fillna("unknown").tolist() if "orientation" in df_species.columns else None
    label_arr = np.asarray(labels)
    groups = label_arr

    # Need at least n_outer * 2 identities for GroupKFold
    unique_ids = np.unique(groups)
    if len(unique_ids) < n_outer * 2:
        print(f"    [SKIP] too few unique IDs ({len(unique_ids)}) for {n_outer}-fold CV")
        return rows

    # Extract all embeddings (cached)
    t0 = time.time()
    all_embs = get_embeddings_cached(
        model_key, img_paths, tta_mode, device, cache_dir, batch_size,
        orientations=orientations, crop_mode=crop_mode,
    )
    extraction_time_ms = (time.time() - t0) * 1000.0 / max(len(img_paths), 1)

    outer_kf = GroupKFold(n_splits=n_outer)
    for fold_id, (train_idx, val_idx) in enumerate(
        outer_kf.split(all_embs, label_arr, groups=groups)
    ):
        embs_train = all_embs[train_idx]
        embs_val = all_embs[val_idx]
        labels_train = label_arr[train_idx]
        labels_val = label_arr[val_idx]

        if len(np.unique(labels_val)) < 2:
            continue

        fold_metrics = evaluate_fold(embs_val, labels_val, embs_train, labels_train)

        rows.append({
            "experiment_id": exp_id,
            "fold_id": fold_id,
            "emb_dim": all_embs.shape[1],
            "extraction_time_ms_per_img": round(extraction_time_ms, 3),
            **fold_metrics,
        })

    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="/storage/home/hcoda1/4/spalamari3/scratch/AnimalCLEF2026")
    p.add_argument("--metadata", default="metadata.csv")
    p.add_argument("--out-csv", default="results/experiment_results.csv")
    p.add_argument("--cache-dir", default="results/embedding_cache")
    p.add_argument("--experiments", nargs="+", default=list(EXPERIMENTS.keys()))
    p.add_argument("--species", nargs="+", default=None, help="Subset of species to run (default: all)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--n-outer-folds", type=int, default=5)
    return p.parse_args()


def main():
    args = parse_args()

    data_root = Path(args.data_dir)
    cache_dir = Path(args.cache_dir)
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    meta_path = data_root / args.metadata if not Path(args.metadata).is_absolute() else Path(args.metadata)
    df = pd.read_csv(meta_path)

    # Use only training split for CV; drop rows with missing species
    df_train = df[(df["split"] == "train") & df["species"].notna()].copy()

    # For datasets where species is NaN, fill from dataset name
    species_nan = df[(df["split"] == "train") & df["species"].isna()].copy()
    if len(species_nan) > 0:
        species_nan["species"] = species_nan["dataset"]
        df_train = pd.concat([df_train, species_nan], ignore_index=True)
    df_train["label_int"] = pd.factorize(df_train["identity"])[0]

    species_list = df_train["species"].unique().tolist()
    if args.species:
        species_list = [s for s in species_list if s in args.species]
    print(f"Species: {species_list}")

    all_results = []

    # Load existing results to allow resuming
    if out_csv.exists():
        existing = pd.read_csv(out_csv)
        all_results = existing.to_dict("records")
        done_keys = {(r["species"], r["experiment_id"]) for r in all_results}
        print(f"Resuming: {len(done_keys)} (species, experiment) already done")
    else:
        done_keys = set()

    for exp_id in args.experiments:
        if exp_id not in EXPERIMENTS:
            print(f"Unknown experiment {exp_id}, skipping")
            continue

        model_key_base, tta_mode, crop_mode = EXPERIMENTS[exp_id]

        for species in species_list:
            if (species, exp_id) in done_keys:
                print(f"  [SKIP] {species} / {exp_id} already in results")
                continue

            df_sp = df_train[df_train["species"] == species].copy()
            print(f"\n--- {exp_id} | species={species} | n={len(df_sp)} ---")

            # Resolve model for E8 (mixed baseline)
            if model_key_base == "mixed":
                model_key = STARTER_SPECIES_MODEL.get(species, "mega")
                tta = "none"
                crop = "none"
            else:
                model_key = model_key_base
                tta = tta_mode
                crop = crop_mode

            # Orientation crop is only meaningful for lynx (flank-viewed animals)
            effective_crop = crop if species == "lynx" else "none"

            try:
                rows = run_species_experiment(
                    exp_id=exp_id,
                    model_key=model_key,
                    tta_mode=tta,
                    df_species=df_sp,
                    data_root=data_root,
                    cache_dir=cache_dir,
                    device=device,
                    n_outer=args.n_outer_folds,
                    batch_size=args.batch_size,
                    crop_mode=effective_crop,
                )
            except Exception as exc:
                print(f"  ERROR: {exc}")
                import traceback; traceback.print_exc()
                continue

            for r in rows:
                r["species"] = species
                r["model"] = model_key
                r["tta_mode"] = tta
                r["crop_mode"] = effective_crop

            all_results.extend(rows)

            # Save incrementally
            pd.DataFrame(all_results).to_csv(out_csv, index=False)
            print(f"  Saved {len(all_results)} rows → {out_csv}")

    print(f"\nDone. Final results: {out_csv}")

    # Print summary table
    if all_results:
        df_res = pd.DataFrame(all_results)
        summary = (
            df_res.groupby(["species", "experiment_id"])["ARI_val"]
            .agg(["mean", "std", "median"])
            .round(4)
        )
        print("\n=== ARI Summary (mean ± std) ===")
        print(summary.to_string())


if __name__ == "__main__":
    main()
