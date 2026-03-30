#!/usr/bin/env python3
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from animalclef_pipeline.config import PipelineConfig, load_config
from animalclef_pipeline.data import (
    build_identity_grouped_kfold_split,
    list_dataset_bundles,
    load_competition_metadata,
    make_calibration_subset,
    make_image_dataset,
)
from animalclef_pipeline.match.wildlife_backend import (
    _PreMaskedImageDataset,
    build_wildlife_tools_channels,
    filter_local_features_by_mask,
)
from animalclef_pipeline.preprocess import build_dataset_pre_transform, compose_image_transforms
from animalclef_pipeline.preprocess.salamander_spots import (
    build_or_load_spot_artifacts,
    resolve_local_mask_artifacts,
)
from animalclef_pipeline.stages.local_match_stage import run_local_matching
from animalclef_pipeline.utils import set_seed


THIS_DIR = Path(__file__).resolve().parent
EXPERIMENT_DIR = THIS_DIR.parent
DEFAULT_RAW_CONFIG = EXPERIMENT_DIR / "configs" / "squarepad-raw-aliked-ratio.yaml"
DEFAULT_BODY_CONFIG = EXPERIMENT_DIR / "configs" / "squarepad-body-aliked-ratio.yaml"
DEFAULT_OUTPUT_JSON = EXPERIMENT_DIR / "artifacts" / "raw_vs_body_match_diagnostics.json"
DEFAULT_OUTPUT_MD = EXPERIMENT_DIR / "artifacts" / "raw_vs_body_match_diagnostics.md"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze why raw ALIKED+LightGlue can beat body-masked matching on the "
            "square-pad Salamander setup."
        )
    )
    parser.add_argument("--raw-config", type=Path, default=DEFAULT_RAW_CONFIG)
    parser.add_argument("--body-config", type=Path, default=DEFAULT_BODY_CONFIG)
    parser.add_argument("--dataset", type=str, default="SalamanderID2025")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--output-md", type=Path, default=DEFAULT_OUTPUT_MD)
    return parser.parse_args()


def _resolve_device(device: str) -> str:
    key = str(device).strip().lower()
    if key != "auto":
        return key
    return "cuda" if torch.cuda.is_available() else "cpu"


def _with_runtime_device(cfg: PipelineConfig, device: str) -> PipelineConfig:
    out = deepcopy(cfg)
    out.runtime.device = str(device)
    out.preprocessing.seg_device = str(device)
    return out


def _use_identity_grouped_cv(cfg: PipelineConfig) -> bool:
    strategy = str(cfg.data.split_strategy).strip().lower()
    return strategy in {"identity_group_kfold", "identity_kfold", "group_kfold", "kfold"}


def _load_bundle_df(cfg: PipelineConfig, dataset_name: str) -> tuple[str, pd.DataFrame]:
    dataset, meta, _ = load_competition_metadata(cfg.data.root_dir)
    bundles = list_dataset_bundles(meta, include=[dataset_name])
    if not bundles:
        raise RuntimeError(f"Dataset '{dataset_name}' not found in metadata.")
    bundle = bundles[0]
    labeled_train = bundle.train_df.dropna(subset=["identity"]).copy()
    if labeled_train.empty:
        raise RuntimeError(f"Dataset '{dataset_name}' has no labeled train rows.")

    train_dev_df = labeled_train
    if _use_identity_grouped_cv(cfg):
        cv_seed = int(cfg.data.cv_seed) if cfg.data.cv_seed is not None else int(cfg.experiment.seed)
        fold = build_identity_grouped_kfold_split(
            labeled_df=labeled_train,
            n_splits=int(cfg.data.cv_n_splits),
            fold_index=int(cfg.data.cv_fold_index),
            seed=cv_seed,
            group_col="identity",
        )
        train_dev_df = fold.train_dev_df

    caps = cfg.data.caps_for_dataset(dataset_name)
    bench_df = make_calibration_subset(
        train_dev_df,
        max_per_id=caps.calib_max_per_id,
        max_total=caps.calib_max_total,
        seed=cfg.experiment.seed,
        min_images_per_identity=2,
    ).reset_index(drop=True)
    return str(dataset.root), bench_df


def _load_pairs(npz_path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(npz_path, allow_pickle=True)
    pairs = np.stack(
        [
            np.asarray(data["pair_i"], dtype=np.int32).reshape(-1),
            np.asarray(data["pair_j"], dtype=np.int32).reshape(-1),
        ],
        axis=1,
    )
    labels = np.asarray(data["pair_label"], dtype=np.int8).reshape(-1)
    return pairs, labels


def _assert_same_pairs(raw_npz: Path, body_npz: Path) -> tuple[np.ndarray, np.ndarray]:
    raw_pairs, raw_labels = _load_pairs(raw_npz)
    body_pairs, body_labels = _load_pairs(body_npz)
    if not np.array_equal(raw_pairs, body_pairs):
        raise RuntimeError("Raw/body pair benchmark pair indices differ.")
    if not np.array_equal(raw_labels, body_labels):
        raise RuntimeError("Raw/body pair benchmark labels differ.")
    return raw_pairs, raw_labels


def _score_pairs_from_matrix(matrix: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    return np.asarray(matrix[pairs[:, 0], pairs[:, 1]], dtype=np.float32)


def _tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, fpr_targets: list[float]) -> dict[str, float]:
    finite = np.isfinite(scores)
    y = np.asarray(y_true[finite], dtype=np.int8)
    s = np.asarray(scores[finite], dtype=np.float32)
    if y.size == 0 or np.unique(y).size < 2:
        return {f"{target:.2f}": float("nan") for target in fpr_targets}
    fpr, tpr, _ = roc_curve(y, s)
    out: dict[str, float] = {}
    for target in fpr_targets:
        out[f"{target:.2f}"] = float(np.interp(float(target), fpr, tpr))
    return out


def _score_summary(y_true: np.ndarray, scores: np.ndarray, fpr_targets: list[float]) -> dict[str, Any]:
    finite = np.isfinite(scores)
    y = np.asarray(y_true[finite], dtype=np.int8)
    s = np.asarray(scores[finite], dtype=np.float32)
    if y.size == 0 or np.unique(y).size < 2:
        return {
            "n_pairs": int(y.size),
            "roc_auc": None,
            "pr_auc": None,
            "score_mean_pos": None,
            "score_mean_neg": None,
            "tpr_at_fpr": {f"{target:.2f}": None for target in fpr_targets},
        }
    pos = y == 1
    neg = y == 0
    return {
        "n_pairs": int(y.size),
        "roc_auc": float(roc_auc_score(y, s)),
        "pr_auc": float(average_precision_score(y, s)),
        "score_mean_pos": float(np.mean(s[pos])) if np.any(pos) else None,
        "score_mean_neg": float(np.mean(s[neg])) if np.any(neg) else None,
        "tpr_at_fpr": _tpr_at_fpr(y, s, fpr_targets),
    }


def _bbox_area_fraction(keypoints_xy: np.ndarray, size: int) -> float:
    pts = np.asarray(keypoints_xy, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 2:
        return 0.0
    x = pts[:, 0]
    y = pts[:, 1]
    width = max(0.0, float(np.max(x) - np.min(x)))
    height = max(0.0, float(np.max(y) - np.min(y)))
    denom = float(max(1, size * size))
    return float((width * height) / denom)


def _keypoint_xy(feature: dict[str, Any]) -> np.ndarray:
    keypoints = feature.get("keypoints")
    if keypoints is None:
        return np.zeros((0, 2), dtype=np.float32)
    if isinstance(keypoints, torch.Tensor):
        arr = keypoints.detach().cpu().numpy()
    else:
        arr = np.asarray(keypoints)
    if arr.ndim != 2 or arr.shape[1] < 2:
        return np.zeros((0, 2), dtype=np.float32)
    return np.asarray(arr[:, :2], dtype=np.float32)


def _nonblack_fraction_outside_mask(image_t: torch.Tensor, mask_sq: np.ndarray) -> tuple[float, float]:
    img = image_t.detach().cpu().numpy()
    if img.ndim != 3:
        return 0.0, 0.0
    img = np.transpose(img, (1, 2, 0))
    mask = np.asarray(mask_sq, dtype=np.uint8) > 0
    outside = ~mask
    if not np.any(outside):
        return 0.0, 0.0
    nonblack = np.any(img > (1.0 / 255.0), axis=2)
    return (
        float(np.mean(nonblack[outside])),
        float(np.mean(mask)),
    )


def _summarize_series(df: pd.DataFrame, cols: list[str]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for col in cols:
        arr = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            out[col] = {"mean": float("nan"), "median": float("nan")}
            continue
        out[col] = {
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
        }
    return out


def _build_feature_diagnostics(
    cfg: PipelineConfig,
    *,
    dataset_name: str,
    root: str,
    bench_df: pd.DataFrame,
    device: str,
    cache_root: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    pre_transform = build_dataset_pre_transform(
        cfg.preprocessing,
        dataset_name,
        runtime_device=device,
    )
    channels = build_wildlife_tools_channels(cfg.local, device=device)
    if "wt_aliked_lg" not in channels:
        raise RuntimeError("Expected wt_aliked_lg channel in config.")
    pipe = channels["wt_aliked_lg"]
    transform = compose_image_transforms(pre_transform, pipe.transform)

    spot_artifacts = build_or_load_spot_artifacts(
        bench_df,
        root=root,
        cfg=cfg.local.salamander_spot,
        local_long_edge=int(cfg.local.local_resize_long_edge),
        runtime_device=device,
        cache_root=cache_root,
    )
    masks_fullres, masks_square = resolve_local_mask_artifacts(spot_artifacts, mask_mode="body")

    raw_ds = make_image_dataset(bench_df, root=root, transform=transform, load_label=True)
    base_ds = make_image_dataset(bench_df, root=root, transform=None, load_label=True)
    masked_ds = _PreMaskedImageDataset(base_ds, masks_fullres)
    masked_ds.transform = transform

    raw_feat_ds = pipe.extractor(raw_ds)
    body_feat_ds = pipe.extractor(masked_ds)

    rows: list[dict[str, Any]] = []
    for idx in range(len(bench_df)):
        image_t, _ = raw_ds[idx]
        raw_feat = raw_feat_ds.features[idx]
        body_feat_pre = body_feat_ds.features[idx]
        raw_inside = filter_local_features_by_mask(raw_feat, masks_square[idx])
        body_inside = filter_local_features_by_mask(body_feat_pre, masks_square[idx])

        raw_xy = _keypoint_xy(raw_feat)
        raw_inside_xy = _keypoint_xy(raw_inside)
        body_xy = _keypoint_xy(body_inside)

        mask = np.asarray(masks_square[idx], dtype=np.uint8)
        nonblack_outside_frac, mask_frac = _nonblack_fraction_outside_mask(image_t, mask)

        off_body_nonblack = 0
        off_body_total = 0
        if raw_xy.size:
            x = np.rint(raw_xy[:, 0]).astype(np.int64)
            y = np.rint(raw_xy[:, 1]).astype(np.int64)
            valid = (x >= 0) & (x < mask.shape[1]) & (y >= 0) & (y < mask.shape[0])
            nonblack = np.any(np.transpose(image_t.detach().cpu().numpy(), (1, 2, 0)) > (1.0 / 255.0), axis=2)
            inside = np.zeros((len(raw_xy),), dtype=bool)
            inside[valid] = mask[y[valid], x[valid]] > 0
            off_body = ~inside
            off_body_total = int(np.sum(off_body))
            if off_body_total > 0:
                off_body_nonblack = int(np.sum(nonblack[y[off_body & valid], x[off_body & valid]]))

        rows.append(
            {
                "index": int(idx),
                "image_id": str(bench_df.iloc[idx]["image_id"]),
                "identity": str(bench_df.iloc[idx]["identity"]),
                "raw_keypoints": int(raw_xy.shape[0]),
                "raw_keypoints_inside_body": int(raw_inside_xy.shape[0]),
                "raw_keypoints_outside_body": int(raw_xy.shape[0] - raw_inside_xy.shape[0]),
                "raw_inside_body_fraction": float(raw_inside_xy.shape[0] / max(1, raw_xy.shape[0])),
                "body_keypoints": int(body_xy.shape[0]),
                "body_vs_raw_fraction": float(body_xy.shape[0] / max(1, raw_xy.shape[0])),
                "raw_bbox_area_fraction": _bbox_area_fraction(raw_xy, mask.shape[0]),
                "raw_inside_bbox_area_fraction": _bbox_area_fraction(raw_inside_xy, mask.shape[0]),
                "body_bbox_area_fraction": _bbox_area_fraction(body_xy, mask.shape[0]),
                "body_mask_fraction": mask_frac,
                "nonblack_outside_body_fraction": nonblack_outside_frac,
                "off_body_nonblack_keypoints": off_body_nonblack,
                "off_body_keypoints_total": off_body_total,
                "off_body_keypoints_on_nonblack_fraction": (
                    float(off_body_nonblack / max(1, off_body_total)) if off_body_total > 0 else 0.0
                ),
            }
        )

    df = pd.DataFrame(rows)
    summary = _summarize_series(
        df,
        [
            "raw_keypoints",
            "raw_keypoints_inside_body",
            "raw_keypoints_outside_body",
            "raw_inside_body_fraction",
            "body_keypoints",
            "body_vs_raw_fraction",
            "raw_bbox_area_fraction",
            "raw_inside_bbox_area_fraction",
            "body_bbox_area_fraction",
            "body_mask_fraction",
            "nonblack_outside_body_fraction",
            "off_body_keypoints_on_nonblack_fraction",
        ],
    )
    summary["n_images"] = {"mean": float(len(df)), "median": float(len(df))}
    return df, summary


def _run_pair_scores(
    cfg: PipelineConfig,
    *,
    dataset_name: str,
    root: str,
    bench_df: pd.DataFrame,
    pairs: np.ndarray,
    device: str,
    cache_root: Path,
) -> np.ndarray:
    pre_transform = build_dataset_pre_transform(
        cfg.preprocessing,
        dataset_name,
        runtime_device=device,
    )
    wt_channels = build_wildlife_tools_channels(cfg.local, device=device)
    mats = run_local_matching(
        ds_name=dataset_name,
        stage="analysis",
        score_mode=cfg.local.match_score_mode,
        wt_channels=wt_channels,
        kornia_channels={},
        meta_df=bench_df,
        root=root,
        pairs=[(int(i), int(j)) for i, j in pairs.tolist()],
        pre_transform=pre_transform,
        salamander_spot_cfg=cfg.local.salamander_spot,
        runtime_device=device,
        local_resize_long_edge=cfg.local.local_resize_long_edge,
        cache_root=cache_root,
    )
    if len(mats) != 1:
        raise RuntimeError(f"Expected exactly one local matrix, got keys={sorted(mats.keys())}")
    matrix = next(iter(mats.values()))
    return _score_pairs_from_matrix(matrix, pairs)


def _pair_dataframe(
    pairs: np.ndarray,
    labels: np.ndarray,
    image_df: pd.DataFrame,
    raw_scores: np.ndarray,
    body_scores: np.ndarray,
) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "pair_i": pairs[:, 0].astype(np.int32),
            "pair_j": pairs[:, 1].astype(np.int32),
            "pair_label": labels.astype(np.int8),
            "raw_score": raw_scores.astype(np.float32),
            "body_score": body_scores.astype(np.float32),
            "raw_minus_body": (raw_scores - body_scores).astype(np.float32),
        }
    )
    image_lookup = image_df.set_index("index")
    out["image_id_i"] = out["pair_i"].map(image_lookup["image_id"])
    out["image_id_j"] = out["pair_j"].map(image_lookup["image_id"])
    out["raw_inside_body_fraction_i"] = out["pair_i"].map(image_lookup["raw_inside_body_fraction"])
    out["raw_inside_body_fraction_j"] = out["pair_j"].map(image_lookup["raw_inside_body_fraction"])
    out["nonblack_outside_body_fraction_i"] = out["pair_i"].map(image_lookup["nonblack_outside_body_fraction"])
    out["nonblack_outside_body_fraction_j"] = out["pair_j"].map(image_lookup["nonblack_outside_body_fraction"])
    out["pair_nonblack_outside_body_fraction"] = (
        out["nonblack_outside_body_fraction_i"] + out["nonblack_outside_body_fraction_j"]
    ) / 2.0
    return out


def _stratified_pair_summary(pair_df: pd.DataFrame, fpr_targets: list[float]) -> dict[str, Any]:
    pair_context = pair_df["pair_nonblack_outside_body_fraction"].to_numpy(dtype=np.float64)
    low_thr = float(np.quantile(pair_context, 0.25))
    high_thr = float(np.quantile(pair_context, 0.75))

    strata = {
        "all_pairs": np.ones(len(pair_df), dtype=bool),
        "low_residual_context": pair_context <= low_thr,
        "high_residual_context": pair_context >= high_thr,
    }

    out: dict[str, Any] = {
        "context_thresholds": {
            "low_q25_max": low_thr,
            "high_q75_min": high_thr,
        }
    }
    labels = pair_df["pair_label"].to_numpy(dtype=np.int8)
    raw_scores = pair_df["raw_score"].to_numpy(dtype=np.float32)
    body_scores = pair_df["body_score"].to_numpy(dtype=np.float32)
    for name, mask in strata.items():
        subset = pair_df.loc[mask].copy()
        y = labels[mask]
        raw_s = raw_scores[mask]
        body_s = body_scores[mask]
        pos = subset["pair_label"].to_numpy(dtype=np.int8) == 1
        out[name] = {
            "n_pairs": int(len(subset)),
            "n_pos_pairs": int(np.sum(pos)),
            "n_neg_pairs": int(np.sum(~pos)),
            "raw": _score_summary(y, raw_s, fpr_targets),
            "body": _score_summary(y, body_s, fpr_targets),
            "raw_minus_body_mean_pos": (
                float(np.mean(subset.loc[pos, "raw_minus_body"])) if np.any(pos) else None
            ),
            "raw_minus_body_mean_neg": (
                float(np.mean(subset.loc[~pos, "raw_minus_body"])) if np.any(~pos) else None
            ),
        }
    return out


def _render_markdown(report: dict[str, Any]) -> str:
    feature = report["feature_summary"]
    pair_all = report["pair_summary"]["all_pairs"]
    pair_low = report["pair_summary"]["low_residual_context"]
    lines = [
        "# Raw vs Body Match Diagnostics",
        "",
        f"- Dataset: `{report['dataset']}`",
        f"- Device used: `{report['device']}`",
        f"- Pair benchmark pairs: `{report['n_pairs']}`",
        "",
        "## Main Read",
        "",
        (
            "Experiment 7 raw local matching is already running on `sam3_masked_rgb_square_pad`, "
            "so ALIKED is not seeing the original full-background image."
        ),
        (
            f"- Mean raw keypoints already inside the body mask: "
            f"`{feature['raw_inside_body_fraction']['mean']:.3f}`"
        ),
        (
            f"- Mean body-masked keypoints as a fraction of raw keypoints: "
            f"`{feature['body_vs_raw_fraction']['mean']:.3f}`"
        ),
        (
            f"- Mean residual non-black pixels outside the body mask after square-pad preprocessing: "
            f"`{feature['nonblack_outside_body_fraction']['mean']:.3f}`"
        ),
        "",
        "## Pair Metrics",
        "",
        (
            f"- All pairs ROC-AUC: raw=`{pair_all['raw']['roc_auc']:.4f}`, "
            f"body=`{pair_all['body']['roc_auc']:.4f}`"
        ),
        (
            f"- All pairs PR-AUC: raw=`{pair_all['raw']['pr_auc']:.4f}`, "
            f"body=`{pair_all['body']['pr_auc']:.4f}`"
        ),
        (
            f"- TPR@FPR=0.05: raw=`{pair_all['raw']['tpr_at_fpr']['0.05']:.4f}`, "
            f"body=`{pair_all['body']['tpr_at_fpr']['0.05']:.4f}`"
        ),
        "",
        "## Low Residual Context Pairs",
        "",
        (
            f"- ROC-AUC on low-residual-context pairs: raw=`{pair_low['raw']['roc_auc']:.4f}`, "
            f"body=`{pair_low['body']['roc_auc']:.4f}`"
        ),
        (
            f"- Mean raw-body score delta on positive low-context pairs: "
            f"`{pair_low['raw_minus_body_mean_pos']:.4f}`"
        ),
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    device = _resolve_device(args.device)

    raw_cfg = _with_runtime_device(load_config(str(args.raw_config)), device)
    body_cfg = _with_runtime_device(load_config(str(args.body_config)), device)
    if str(raw_cfg.experiment.name) == str(body_cfg.experiment.name):
        raise RuntimeError("Raw/body configs must differ.")
    set_seed(int(raw_cfg.experiment.seed))

    dataset_name = str(args.dataset)
    root, bench_df = _load_bundle_df(raw_cfg, dataset_name)

    raw_pair_npz = Path(raw_cfg.logging.save_dir).expanduser() / "pair_benchmark" / dataset_name / "pair_benchmark.npz"
    body_pair_npz = Path(body_cfg.logging.save_dir).expanduser() / "pair_benchmark" / dataset_name / "pair_benchmark.npz"
    pairs, labels = _assert_same_pairs(raw_pair_npz, body_pair_npz)

    raw_scores = _run_pair_scores(
        raw_cfg,
        dataset_name=dataset_name,
        root=root,
        bench_df=bench_df,
        pairs=pairs,
        device=device,
        cache_root=Path(raw_cfg.logging.save_dir).expanduser() / dataset_name,
    )
    body_scores = _run_pair_scores(
        body_cfg,
        dataset_name=dataset_name,
        root=root,
        bench_df=bench_df,
        pairs=pairs,
        device=device,
        cache_root=Path(body_cfg.logging.save_dir).expanduser() / dataset_name,
    )

    image_df, feature_summary = _build_feature_diagnostics(
        body_cfg,
        dataset_name=dataset_name,
        root=root,
        bench_df=bench_df,
        device=device,
        cache_root=Path(body_cfg.logging.save_dir).expanduser() / dataset_name,
    )
    pair_df = _pair_dataframe(pairs, labels, image_df, raw_scores, body_scores)

    fpr_targets = [0.01, 0.05, 0.10]
    pair_summary = _stratified_pair_summary(pair_df, fpr_targets)

    report = {
        "dataset": dataset_name,
        "device": device,
        "raw_config": str(args.raw_config),
        "body_config": str(args.body_config),
        "n_images": int(len(image_df)),
        "n_pairs": int(len(pair_df)),
        "feature_summary": feature_summary,
        "pair_summary": pair_summary,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    image_df.to_csv(args.output_json.with_name(args.output_json.stem + "_images.csv"), index=False)
    pair_df.to_csv(args.output_json.with_name(args.output_json.stem + "_pairs.csv"), index=False)
    with args.output_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
    with args.output_md.open("w", encoding="utf-8") as f:
        f.write(_render_markdown(report))

    print(json.dumps({"output_json": str(args.output_json), "output_md": str(args.output_md)}, indent=2))


if __name__ == "__main__":
    main()
