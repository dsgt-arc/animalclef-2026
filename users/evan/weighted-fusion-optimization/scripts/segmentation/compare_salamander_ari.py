#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare salamander validation ARI for segmentation preprocessing variants "
            "against baseline using the same split and pipeline settings."
        )
    )
    parser.add_argument("--config", type=str, required=True, help="Pipeline config used as the evaluation baseline.")
    parser.add_argument("--dataset", type=str, default="SalamanderID2025", help="Dataset name to evaluate.")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["baseline", "masked_rgb"],
        help="Variants to run. Supported: baseline masked_rgb mask_crop",
    )
    parser.add_argument(
        "--mask-dir",
        type=str,
        default="experiments/salamander-seg/001-sam3-pseudolabel/artifacts/masks/train",
        help="Directory containing segmentation masks named <image_id>.png",
    )
    parser.add_argument(
        "--render-dir",
        type=str,
        default="experiments/salamander-seg/004-pipeline-ablation/artifacts/compare_ari/rendered",
        help="Directory where rendered variant images are written.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default="experiments/salamander-seg/004-pipeline-ablation/artifacts/compare_ari/results.json",
        help="Path to write machine-readable comparison output.",
    )
    parser.add_argument(
        "--crop-margin-frac",
        type=float,
        default=0.08,
        help="Crop margin fraction used for mask_crop rendering.",
    )
    parser.add_argument(
        "--background-value",
        type=int,
        default=0,
        help="Background fill value (0-255) for masked_rgb rendering.",
    )
    parser.add_argument("--overwrite-render", action="store_true", help="Re-render variant images even if cached.")
    parser.add_argument(
        "--skip-local",
        action="store_true",
        help="Disable wildlife-tools and Kornia channels (global-only, fast sanity mode).",
    )
    parser.add_argument(
        "--limit-calib",
        type=int,
        default=0,
        help="Optional cap for calibration rows (for smoke testing only).",
    )
    parser.add_argument(
        "--limit-val",
        type=int,
        default=0,
        help="Optional cap for validation rows (for smoke testing only).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional override for cfg.experiment.seed.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional runtime device override (e.g. cpu, cuda).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help=(
            "Override dataloader worker count for global and local pipelines. "
            "Default 0 avoids multiprocessing semaphore issues in restricted environments."
        ),
    )
    return parser.parse_args()


def _log(message: str) -> None:
    print(message, flush=True)


def _resolve_image_path(path_value: str, root_dir: Path) -> Path:
    p = Path(str(path_value))
    if p.is_absolute() and p.exists():
        return p
    candidate = (root_dir / p).expanduser()
    if candidate.exists():
        return candidate
    return p.expanduser()


def _bbox(mask_u8: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask_u8 > 0)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def _expand_bbox(
    bbox: tuple[int, int, int, int],
    width: int,
    height: int,
    margin_frac: float,
) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = bbox
    bw = x1 - x0 + 1
    bh = y1 - y0 + 1
    mx = int(round(float(bw) * float(margin_frac)))
    my = int(round(float(bh) * float(margin_frac)))
    cx0 = max(0, x0 - mx)
    cy0 = max(0, y0 - my)
    cx1 = min(width - 1, x1 + mx)
    cy1 = min(height - 1, y1 + my)
    return cx0, cy0, cx1, cy1


def _limit_rows(df: pd.DataFrame, limit: int, seed: int) -> pd.DataFrame:
    if limit <= 0 or len(df) <= limit:
        return df.reset_index(drop=True)
    sampled = df.sample(n=int(limit), random_state=int(seed)).reset_index(drop=True)
    if "identity" in sampled.columns:
        counts = sampled["identity"].value_counts()
        keep = counts[counts >= 2].index
        sampled = sampled[sampled["identity"].isin(keep)].copy()
    return sampled.reset_index(drop=True)


def _prepare_subset_paths(df: pd.DataFrame, root_dir: Path) -> pd.DataFrame:
    out = df.copy()
    out["path_original"] = out["path"].map(lambda p: str(_resolve_image_path(str(p), root_dir)))
    out["path"] = out["path_original"]
    return out


def _render_variant_paths(
    subset_df: pd.DataFrame,
    variant: str,
    *,
    mask_dir: Path,
    render_dir: Path,
    crop_margin_frac: float,
    background_value: int,
    overwrite_render: bool,
) -> tuple[dict[str, str], dict[str, int]]:
    if variant == "baseline":
        mapping = {
            str(row.image_id): str(row.path_original)
            for row in subset_df[["image_id", "path_original"]].drop_duplicates("image_id").itertuples(index=False)
        }
        return mapping, {"rendered": 0, "cached": 0, "fallback_original": len(mapping), "ok": len(mapping)}

    if variant not in {"masked_rgb", "mask_crop"}:
        raise ValueError(f"Unsupported variant: {variant}")

    variant_dir = render_dir / variant
    variant_dir.mkdir(parents=True, exist_ok=True)

    stats: Counter[str] = Counter()
    mapping: dict[str, str] = {}

    unique_rows = subset_df[["image_id", "path_original"]].drop_duplicates("image_id")
    bg_value = int(np.clip(int(background_value), 0, 255))

    for row in unique_rows.itertuples(index=False):
        image_id = str(row.image_id)
        original_path = Path(str(row.path_original))
        out_path = variant_dir / f"{image_id}.jpg"

        if out_path.exists() and not overwrite_render:
            mapping[image_id] = str(out_path)
            stats["cached"] += 1
            continue

        if not original_path.exists():
            mapping[image_id] = str(original_path)
            stats["missing_image"] += 1
            stats["fallback_original"] += 1
            continue

        mask_path = mask_dir / f"{image_id}.png"
        if not mask_path.exists():
            mapping[image_id] = str(original_path)
            stats["missing_mask"] += 1
            stats["fallback_original"] += 1
            continue

        image = cv2.imread(str(original_path), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            mapping[image_id] = str(original_path)
            stats["image_read_error"] += 1
            stats["fallback_original"] += 1
            continue
        if mask is None:
            mapping[image_id] = str(original_path)
            stats["mask_read_error"] += 1
            stats["fallback_original"] += 1
            continue

        height, width = int(image.shape[0]), int(image.shape[1])
        mask = np.where(mask > 127, 255, 0).astype(np.uint8)
        if mask.shape[0] != height or mask.shape[1] != width:
            mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)

        bbox = _bbox(mask)
        if bbox is None:
            mapping[image_id] = str(original_path)
            stats["empty_mask"] += 1
            stats["fallback_original"] += 1
            continue

        if variant == "masked_rgb":
            rendered = image.copy()
            rendered[mask == 0] = (bg_value, bg_value, bg_value)
        else:
            cx0, cy0, cx1, cy1 = _expand_bbox(
                bbox,
                width=width,
                height=height,
                margin_frac=float(crop_margin_frac),
            )
            rendered = image[cy0 : cy1 + 1, cx0 : cx1 + 1]

        cv2.imwrite(str(out_path), rendered)
        mapping[image_id] = str(out_path)
        stats["rendered"] += 1

    stats["ok"] = int(len(mapping))
    return mapping, dict(stats)


def _apply_variant_paths(base_df: pd.DataFrame, path_map: dict[str, str]) -> pd.DataFrame:
    out = base_df.copy()
    mapped = out["image_id"].astype(str).map(path_map)
    fallback = out["path_original"].astype(str)
    out["path"] = mapped.fillna(fallback)
    return out


def _apply_local_calibrators(
    raw_mats: dict[str, np.ndarray],
    calibrators: dict[str, object | None],
) -> tuple[dict[str, np.ndarray], int]:
    out: dict[str, np.ndarray] = {}
    dropped = 0
    for name, raw in raw_mats.items():
        calibrator = calibrators.get(name)
        if calibrator is None:
            dropped += 1
            continue
        out[name] = apply_calibrator(raw, calibrator)
    return out, dropped


def _threshold_grid_for_dataset(cfg: Any, dataset_name: str) -> list[float]:
    threshold_grid = list(cfg.clustering.agglo_threshold_grid)
    fixed_thr = cfg.clustering.fixed_threshold_by_dataset.get(dataset_name)
    if fixed_thr is not None:
        threshold_grid = [float(fixed_thr)]
    if not threshold_grid:
        raise ValueError("clustering.agglo_threshold_grid is empty and no fixed threshold is configured")
    return threshold_grid


def _variant_metrics(
    *,
    variant: str,
    cfg: Any,
    dataset_name: str,
    root: str,
    calib_df: pd.DataFrame,
    val_df: pd.DataFrame,
    global_pipes: list[Any],
    wt_channels: dict[str, Any],
    kornia_channels: dict[str, Any],
) -> dict[str, Any]:
    from sklearn.metrics import adjusted_rand_score

    from animalclef_pipeline.calibrate import (
        apply_calibrator,
        fit_isotonic_from_pairs,
        sample_calibration_pairs,
    )
    from animalclef_pipeline.cluster import (
        build_connectivity_from_pairs,
        cluster_with_agglomerative,
        tune_agglo_threshold,
    )
    from animalclef_pipeline.eval import bcubed_f1, pairwise_f1
    from animalclef_pipeline.embed import compute_global_similarity
    from animalclef_pipeline.fusion import combine_global_local, optimize_weights_powell
    from animalclef_pipeline.match import compute_kornia_matrices, compute_wildlife_tools_matrices
    from animalclef_pipeline.shortlist import (
        build_knn_from_similarity,
        build_pairs_from_knn,
        top_b_from_knn,
    )

    t_start = time.perf_counter()
    threshold_grid = _threshold_grid_for_dataset(cfg, dataset_name)

    global_calibrator = None
    local_calibrators: dict[str, object | None] = {}
    pair_counts: dict[str, int] = {
        "calib_knn_pairs": 0,
        "calib_local_pairs": 0,
        "val_knn_pairs": 0,
        "val_local_pairs": 0,
    }

    if len(calib_df) >= 20 and calib_df["identity"].nunique() >= 4:
        calib_sim, _ = compute_global_similarity(
            calib_df,
            root=root,
            pipes=global_pipes,
            pre_transform=None,
        )

        calib_knn_idx, calib_knn_scores = build_knn_from_similarity(calib_sim, k=cfg.retrieval.k)
        calib_pairs = build_pairs_from_knn(calib_knn_idx, mutual=cfg.retrieval.mutual_knn)
        pair_counts["calib_knn_pairs"] = int(len(calib_pairs))

        calib_knn_topb, _, _ = top_b_from_knn(calib_knn_idx, calib_knn_scores, b=cfg.retrieval.b)
        calib_local_pairs = build_pairs_from_knn(calib_knn_topb, mutual=cfg.retrieval.mutual_knn)
        pair_counts["calib_local_pairs"] = int(len(calib_local_pairs))

        calib_labels = calib_df["identity"].astype(str).to_numpy()
        sampled_pairs = sample_calibration_pairs(
            labels=calib_labels,
            candidate_pairs=calib_pairs,
            positives_per_id=cfg.calibration.positive_pairs_per_id,
            hard_negative_ratio=cfg.calibration.hard_negative_ratio,
            seed=cfg.experiment.seed,
        )

        global_calibrator = fit_isotonic_from_pairs(
            scores_matrix=calib_sim,
            labels=calib_labels,
            pairs=sampled_pairs,
            min_pairs=cfg.calibration.min_pairs_per_channel,
        )

        calib_local_pair_set = set(calib_local_pairs)
        calib_local_pair_set.update(sampled_pairs)
        calib_local_pairs_full = sorted(calib_local_pair_set)

        wt_calib_raw = compute_wildlife_tools_matrices(
            wt_channels,
            meta_df=calib_df,
            root=root,
            pairs=calib_local_pairs_full,
            pre_transform=None,
        )
        k_calib_raw = compute_kornia_matrices(
            kornia_channels,
            meta_df=calib_df,
            root=root,
            pairs=calib_local_pairs_full,
            pre_transform=None,
        )
        local_calib_raw = {**wt_calib_raw, **k_calib_raw}

        for name, raw_mat in local_calib_raw.items():
            local_calibrators[name] = fit_isotonic_from_pairs(
                scores_matrix=raw_mat,
                labels=calib_labels,
                pairs=sampled_pairs,
                min_pairs=cfg.calibration.min_pairs_per_channel,
            )

    y_val = val_df["identity"].astype(str).to_numpy()
    y_val_int, _ = pd.factorize(y_val)

    val_global_raw, _ = compute_global_similarity(
        val_df,
        root=root,
        pipes=global_pipes,
        pre_transform=None,
    )
    val_global = apply_calibrator(val_global_raw, global_calibrator)

    val_knn_idx, val_knn_scores = build_knn_from_similarity(val_global, k=cfg.retrieval.k)
    val_pairs = build_pairs_from_knn(val_knn_idx, mutual=cfg.retrieval.mutual_knn)
    pair_counts["val_knn_pairs"] = int(len(val_pairs))
    val_connectivity = build_connectivity_from_pairs(len(val_df), val_pairs)

    val_knn_topb, _, b_val = top_b_from_knn(val_knn_idx, val_knn_scores, b=cfg.retrieval.b)
    val_local_pairs = build_pairs_from_knn(val_knn_topb, mutual=cfg.retrieval.mutual_knn)
    pair_counts["val_local_pairs"] = int(len(val_local_pairs))

    wt_val_raw = compute_wildlife_tools_matrices(
        wt_channels,
        meta_df=val_df,
        root=root,
        pairs=val_local_pairs,
        pre_transform=None,
    )
    k_val_raw = compute_kornia_matrices(
        kornia_channels,
        meta_df=val_df,
        root=root,
        pairs=val_local_pairs,
        pre_transform=None,
    )
    val_local_raw = {**wt_val_raw, **k_val_raw}
    val_local, dropped_channels = _apply_local_calibrators(
        raw_mats=val_local_raw,
        calibrators=local_calibrators,
    )

    alpha = float(cfg.fusion.alpha_initial)
    weights: dict[str, float] = {}
    fusion_method = str(cfg.fusion.method).strip().lower()
    agglo_thr = float(threshold_grid[0])

    if val_local:
        if fusion_method == "powell_linear":
            objective_connectivity = val_connectivity if cfg.fusion.use_connectivity_in_objective else None
            weights, alpha, _, agglo_thr = optimize_weights_powell(
                global_sim01=val_global,
                channel_matrices=val_local,
                labels_int=y_val_int,
                threshold_grid=threshold_grid,
                alpha_initial=cfg.fusion.alpha_initial,
                optimize_alpha=cfg.fusion.optimize_alpha,
                alpha_min=cfg.fusion.alpha_min,
                alpha_max=cfg.fusion.alpha_max,
                weight_floor=cfg.fusion.weight_floor,
                entropy_reg=cfg.fusion.entropy_reg,
                num_restarts=cfg.fusion.num_restarts,
                seed=cfg.experiment.seed,
                bagging_mode=cfg.fusion.bagging_mode,
                connectivity=objective_connectivity,
            )
            fused_val = combine_global_local(
                val_global,
                val_local,
                weights=weights,
                alpha=alpha,
                bagging_mode=cfg.fusion.bagging_mode,
            )
        elif fusion_method in {"equal_average", "wildfusion_average"}:
            fused_val = combine_global_local(
                val_global,
                val_local,
                weights=weights,
                alpha=alpha,
                bagging_mode=cfg.fusion.bagging_mode,
            )
        else:
            raise ValueError(f"Unsupported fusion.method='{cfg.fusion.method}'")
    else:
        fused_val = val_global

    ari_agglo, agglo_thr = tune_agglo_threshold(
        fused_val,
        y_val_int,
        threshold_grid,
        connectivity=val_connectivity,
    )
    val_pred = cluster_with_agglomerative(fused_val, agglo_thr, connectivity=val_connectivity)

    ari_selected = float(adjusted_rand_score(y_val_int, val_pred))
    p_pair, r_pair, f1_pair = pairwise_f1(y_val_int, val_pred)
    p_b3, r_b3, f1_b3 = bcubed_f1(y_val_int, val_pred)

    cluster_sizes = np.bincount(val_pred)
    n_clusters = int(cluster_sizes.shape[0])
    n_singletons = int(np.sum(cluster_sizes == 1))

    elapsed = time.perf_counter() - t_start
    return {
        "variant": variant,
        "ari_selected": ari_selected,
        "ari_agglo": float(ari_agglo),
        "pairwise_precision": float(p_pair),
        "pairwise_recall": float(r_pair),
        "pairwise_f1": float(f1_pair),
        "bcubed_precision": float(p_b3),
        "bcubed_recall": float(r_b3),
        "bcubed_f1": float(f1_b3),
        "agglo_threshold": float(agglo_thr),
        "alpha": float(alpha),
        "n_clusters": n_clusters,
        "n_singletons": n_singletons,
        "n_val_images": int(len(val_df)),
        "n_val_identities": int(val_df["identity"].nunique()),
        "n_local_channels_raw": int(len(val_local_raw)),
        "n_local_channels_used": int(len(val_local)),
        "n_local_channels_dropped": int(dropped_channels),
        "pair_counts": pair_counts,
        "weights": {k: float(v) for k, v in sorted(weights.items())},
        "elapsed_sec": float(elapsed),
        "b_effective": int(b_val),
    }


def _fmt_float(value: float | None) -> str:
    if value is None:
        return ""
    return f"{float(value):.4f}"


def _print_report(results: list[dict[str, Any]]) -> None:
    if not results:
        return

    by_variant = {str(r["variant"]): r for r in results}
    baseline = by_variant.get("baseline")

    print("\n# Salamander Validation Comparison")
    headers = [
        "variant",
        "ari_selected",
        "pairwise_f1",
        "pairwise_recall",
        "bcubed_f1",
        "n_clusters",
        "n_singletons",
        "agglo_threshold",
        "alpha",
        "elapsed_sec",
    ]
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join(["---"] * len(headers)) + " |")
    for item in results:
        row = [
            str(item["variant"]),
            _fmt_float(item.get("ari_selected")),
            _fmt_float(item.get("pairwise_f1")),
            _fmt_float(item.get("pairwise_recall")),
            _fmt_float(item.get("bcubed_f1")),
            str(item.get("n_clusters", "")),
            str(item.get("n_singletons", "")),
            _fmt_float(item.get("agglo_threshold")),
            _fmt_float(item.get("alpha")),
            _fmt_float(item.get("elapsed_sec")),
        ]
        print("| " + " | ".join(row) + " |")

    if baseline is None:
        return

    print("\n# Delta vs baseline")
    print("| variant | delta_ari | delta_pairwise_f1 | delta_pairwise_recall | delta_clusters | delta_singletons |")
    print("| --- | --- | --- | --- | --- | --- |")
    for item in results:
        if str(item["variant"]) == "baseline":
            continue
        d_ari = float(item["ari_selected"]) - float(baseline["ari_selected"])
        d_f1 = float(item["pairwise_f1"]) - float(baseline["pairwise_f1"])
        d_recall = float(item["pairwise_recall"]) - float(baseline["pairwise_recall"])
        d_clusters = int(item["n_clusters"]) - int(baseline["n_clusters"])
        d_singletons = int(item["n_singletons"]) - int(baseline["n_singletons"])
        print(
            f"| {item['variant']} | {d_ari:+.4f} | {d_f1:+.4f} | {d_recall:+.4f} | {d_clusters:+d} | {d_singletons:+d} |"
        )


def main() -> None:
    args = parse_args()

    from animalclef_pipeline.config import load_config
    from animalclef_pipeline.data import (
        list_dataset_bundles,
        load_competition_metadata,
        make_calibration_subset,
        make_validation_subset,
    )
    from animalclef_pipeline.embed import build_global_pipelines
    from animalclef_pipeline.match import build_kornia_channels, build_wildlife_tools_channels
    from animalclef_pipeline.utils import set_seed

    cfg = load_config(args.config)
    if args.seed is not None:
        cfg.experiment.seed = int(args.seed)
    if args.device is not None:
        cfg.runtime.device = str(args.device)
    cfg.global_model.num_workers = int(max(0, args.num_workers))
    cfg.local.pair_num_workers = int(max(0, args.num_workers))

    set_seed(cfg.experiment.seed)

    dataset_name = str(args.dataset)
    variants = [str(v).strip().lower() for v in args.variants]
    valid_variants = {"baseline", "masked_rgb", "mask_crop"}
    invalid = [v for v in variants if v not in valid_variants]
    if invalid:
        raise ValueError(f"Unsupported variants: {invalid}. Supported: {sorted(valid_variants)}")

    root_dir = Path(cfg.data.root_dir).expanduser()
    mask_dir = Path(args.mask_dir).expanduser()
    render_dir = Path(args.render_dir).expanduser()
    output_json = Path(args.output_json).expanduser()
    output_json.parent.mkdir(parents=True, exist_ok=True)
    render_dir.mkdir(parents=True, exist_ok=True)

    if not mask_dir.exists() and any(v != "baseline" for v in variants):
        raise FileNotFoundError(f"Mask directory not found: {mask_dir}")

    _log(f"Loading metadata from {root_dir}")
    _, meta, _ = load_competition_metadata(str(root_dir))
    bundles = list_dataset_bundles(meta, include=[dataset_name])
    if not bundles:
        raise RuntimeError(f"Dataset '{dataset_name}' not found in metadata")

    bundle = bundles[0]
    train_df = bundle.train_df.dropna(subset=["identity"]).copy()

    caps = cfg.data.caps_for_dataset(dataset_name)
    calib_df = make_calibration_subset(
        train_df,
        max_per_id=caps.calib_max_per_id,
        max_total=caps.calib_max_total,
        seed=cfg.experiment.seed,
    )
    val_df = make_validation_subset(
        train_df,
        excluded_image_ids=set(calib_df["image_id"].tolist()),
        max_per_id=caps.val_max_per_id,
        max_total=caps.val_max_total,
        seed=cfg.experiment.seed + 7,
    )

    if args.limit_calib > 0:
        calib_df = _limit_rows(calib_df, limit=int(args.limit_calib), seed=cfg.experiment.seed)
    if args.limit_val > 0:
        val_df = _limit_rows(val_df, limit=int(args.limit_val), seed=cfg.experiment.seed + 7)

    if len(calib_df) < 20 or calib_df["identity"].nunique() < 4:
        _log("Warning: calibration subset is small; local channel calibration may be skipped.")
    if len(val_df) < 16 or val_df["identity"].nunique() < 4:
        raise RuntimeError(
            "Validation subset too small for meaningful ARI comparison. "
            "Increase data caps or remove smoke-test limits."
        )

    calib_df = _prepare_subset_paths(calib_df, root_dir=root_dir)
    val_df = _prepare_subset_paths(val_df, root_dir=root_dir)

    all_subset = pd.concat([calib_df, val_df], axis=0, ignore_index=True)

    _log("Building global feature pipelines")
    global_pipes = build_global_pipelines(cfg.global_model, device=cfg.runtime.device)

    if args.skip_local:
        wt_channels = {}
        kornia_channels = {}
        _log("Running in global-only mode (--skip-local)")
    else:
        _log("Building wildlife-tools local channels")
        wt_channels = build_wildlife_tools_channels(cfg.local, device=cfg.runtime.device)
        _log("Building Kornia local channels")
        kornia_channels = build_kornia_channels(cfg.local, device=cfg.runtime.device)

    results: list[dict[str, Any]] = []
    render_stats: dict[str, dict[str, int]] = {}

    for variant in variants:
        _log(f"\n=== Variant: {variant} ===")
        path_map, variant_render_stats = _render_variant_paths(
            all_subset,
            variant=variant,
            mask_dir=mask_dir,
            render_dir=render_dir,
            crop_margin_frac=float(args.crop_margin_frac),
            background_value=int(args.background_value),
            overwrite_render=bool(args.overwrite_render),
        )
        render_stats[variant] = variant_render_stats

        calib_variant = _apply_variant_paths(calib_df, path_map)
        val_variant = _apply_variant_paths(val_df, path_map)

        metrics = _variant_metrics(
            variant=variant,
            cfg=cfg,
            dataset_name=dataset_name,
            root="/",
            calib_df=calib_variant,
            val_df=val_variant,
            global_pipes=global_pipes,
            wt_channels=wt_channels,
            kornia_channels=kornia_channels,
        )
        results.append(metrics)

        _log(
            f"[{variant}] ari={metrics['ari_selected']:.4f} pairwise_f1={metrics['pairwise_f1']:.4f} "
            f"clusters={metrics['n_clusters']} singletons={metrics['n_singletons']}"
        )

    payload: dict[str, Any] = {
        "config": str(Path(args.config).expanduser()),
        "dataset": dataset_name,
        "seed": int(cfg.experiment.seed),
        "device": str(cfg.runtime.device),
        "variants": variants,
        "subset": {
            "n_calib": int(len(calib_df)),
            "n_calib_identities": int(calib_df["identity"].nunique()),
            "n_val": int(len(val_df)),
            "n_val_identities": int(val_df["identity"].nunique()),
        },
        "render": {
            "mask_dir": str(mask_dir),
            "render_dir": str(render_dir),
            "crop_margin_frac": float(args.crop_margin_frac),
            "background_value": int(args.background_value),
            "stats": render_stats,
        },
        "results": results,
    }

    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _print_report(results)
    _log(f"\nWrote comparison JSON: {output_json}")


if __name__ == "__main__":
    main()
