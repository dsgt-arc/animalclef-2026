from __future__ import annotations

import argparse
import pickle
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from .calibration import apply_calibrator, fit_isotonic_from_pairs, sample_calibration_pairs
from .cluster_agglo import build_connectivity_from_pairs, cluster_with_agglomerative, tune_agglo_threshold
from .config import DatasetSamplingCaps, PipelineConfig, load_config
from .data import (
    list_dataset_bundles,
    load_competition_metadata,
    make_calibration_subset,
    make_validation_subset,
)
from .eval import bcubed_f1, pairwise_f1
from .features_global import build_global_pipelines, compute_global_similarity
from .fusion import combine_global_local, optimize_weights_powell
from .graph_build import graph_stats
from .io_submission import build_prediction_frame, write_submission
from .local_kornia import build_kornia_channels, compute_kornia_matrices
from .local_wildlife_tools import build_wildlife_tools_channels, compute_wildlife_tools_matrices
from .preprocess import build_dataset_pre_transform, resolve_preprocess_mode
from .retrieval import build_knn_from_similarity, build_pairs_from_knn, top_b_from_knn
from .utils import ensure_dir, set_seed, write_json


def _save_calibrator(path: Path, calibrator) -> None:
    if calibrator is None:
        return
    with path.open("wb") as f:
        pickle.dump(calibrator, f)


def _equal_weights(names: list[str]) -> dict[str, float]:
    if not names:
        return {}
    w = 1.0 / len(names)
    return {name: w for name in names}


def _apply_local_calibrators(
    raw_mats: dict[str, np.ndarray],
    calibrators: dict[str, object | None],
    dataset_name: str,
    stage: str,
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for name, raw in raw_mats.items():
        calibrator = calibrators.get(name)
        if calibrator is None:
            _log(
                f"[{dataset_name}] Skipping local channel '{name}' at {stage}: "
                "calibrator unavailable (insufficient calibration pairs)."
            )
            continue
        out[name] = apply_calibrator(raw, calibrator)
    return out


def _dataset_caps(cfg: PipelineConfig, dataset_name: str) -> DatasetSamplingCaps:
    return cfg.data.caps_for_dataset(dataset_name)


def _log(message: str) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}", flush=True)


def run_pipeline(cfg: PipelineConfig) -> Path:
    set_seed(cfg.experiment.seed)
    out_root = ensure_dir(cfg.logging.save_dir)

    _log("Loading AnimalCLEF2026 metadata...")
    dataset, meta, sample = load_competition_metadata(cfg.data.root_dir)
    bundles = list_dataset_bundles(meta, include=cfg.data.datasets)
    if not bundles:
        raise RuntimeError("No datasets selected. Check config.data.datasets")
    all_datasets = set(meta["dataset"].astype(str).unique().tolist())
    selected_datasets = {bundle.name for bundle in bundles}
    partial_submission = selected_datasets != all_datasets

    _log("Building global pipelines...")
    global_pipes = build_global_pipelines(cfg.global_model, device=cfg.runtime.device)
    _log("Building wildlife-tools local channels...")
    wt_channels = build_wildlife_tools_channels(cfg.local, device=cfg.runtime.device)
    _log("Building Kornia local channels...")
    kornia_channels = build_kornia_channels(cfg.local, device=cfg.runtime.device)
    _log(
        f"Channel inventory: global={len(global_pipes)} wildlife_tools={len(wt_channels)} kornia={len(kornia_channels)}"
    )

    pred_frames: list[pd.DataFrame] = []
    summary: dict[str, dict[str, object]] = {}

    for bundle in bundles:
        ds_name = bundle.name
        ds_out = ensure_dir(out_root / ds_name)
        _log(f"=== Dataset: {ds_name} ===")
        preprocess_mode = resolve_preprocess_mode(cfg.preprocessing, ds_name)
        pre_transform = build_dataset_pre_transform(cfg.preprocessing, ds_name)
        _log(f"[{ds_name}] preprocessing.mode={preprocess_mode}")

        train_df = bundle.train_df
        test_df = bundle.test_df
        labeled_train = train_df.dropna(subset=["identity"]).copy()
        caps = _dataset_caps(cfg, ds_name)

        calib_df = make_calibration_subset(
            labeled_train,
            max_per_id=caps.calib_max_per_id,
            max_total=caps.calib_max_total,
            seed=cfg.experiment.seed,
        )
        val_df = make_validation_subset(
            labeled_train,
            excluded_image_ids=set(calib_df["image_id"].tolist()),
            max_per_id=caps.val_max_per_id,
            max_total=caps.val_max_total,
            seed=cfg.experiment.seed + 7,
        )

        _log(f"train={len(train_df)} test={len(test_df)} calib={len(calib_df)} val={len(val_df)}")
        _log(
            "caps="
            f"(calib_max_per_id={caps.calib_max_per_id}, "
            f"calib_max_total={caps.calib_max_total}, "
            f"val_max_per_id={caps.val_max_per_id}, "
            f"val_max_total={caps.val_max_total})"
        )

        global_calibrator = None
        local_calibrators: dict[str, object | None] = {}
        calib_pairs_n = 0
        calib_local_pairs_n = 0
        val_pairs_n = 0
        val_local_pairs_n = 0
        test_pairs_n = 0
        test_local_pairs_n = 0
        b_effective = 0

        # -----------------------------
        # Calibration stage
        # -----------------------------
        if len(calib_df) >= 20 and calib_df["identity"].nunique() >= 4:
            _log(f"[{ds_name}] Calibration stage started")
            t_stage = time.perf_counter()

            _log(f"[{ds_name}] Computing global calibration similarity")
            t0 = time.perf_counter()
            calib_sim, _ = compute_global_similarity(
                calib_df,
                root=dataset.root,
                pipes=global_pipes,
                pre_transform=pre_transform,
            )
            _log(f"[{ds_name}] Global calibration similarity done in {time.perf_counter() - t0:.1f}s")
            np.save(ds_out / "calib_global_sim.npy", calib_sim.astype(np.float32))

            _log(f"[{ds_name}] Building calibration KNN (k={cfg.retrieval.k}, mutual={cfg.retrieval.mutual_knn})")
            t0 = time.perf_counter()
            calib_knn_idx, calib_knn_scores = build_knn_from_similarity(calib_sim, k=cfg.retrieval.k)
            calib_pairs = build_pairs_from_knn(calib_knn_idx, mutual=cfg.retrieval.mutual_knn)
            calib_pairs_n = len(calib_pairs)
            _log(
                f"[{ds_name}] Calibration KNN built in {time.perf_counter() - t0:.1f}s with {len(calib_pairs)} candidate pairs"
            )
            calib_knn_topb, _, b_calib = top_b_from_knn(calib_knn_idx, calib_knn_scores, b=cfg.retrieval.b)
            calib_local_pairs = build_pairs_from_knn(calib_knn_topb, mutual=cfg.retrieval.mutual_knn)
            calib_local_pairs_n = len(calib_local_pairs)
            _log(
                f"[{ds_name}] Calibration local shortlist built (b={b_calib}) with {calib_local_pairs_n} pairs"
            )
            np.save(ds_out / "calib_knn_indices.npy", calib_knn_idx)
            np.save(ds_out / "calib_knn_scores.npy", calib_knn_scores)

            calib_labels = calib_df["identity"].astype(str).values
            _log(f"[{ds_name}] Sampling calibration pairs")
            sampled_pairs = sample_calibration_pairs(
                labels=calib_labels,
                candidate_pairs=calib_pairs,
                positives_per_id=cfg.calibration.positive_pairs_per_id,
                hard_negative_ratio=cfg.calibration.hard_negative_ratio,
                seed=cfg.experiment.seed,
            )
            _log(f"[{ds_name}] Sampled {len(sampled_pairs)} calibration pairs")

            calib_local_pair_set = set(calib_local_pairs)
            calib_local_pair_set.update(sampled_pairs)
            calib_local_pairs_full = sorted(calib_local_pair_set)
            _log(
                f"[{ds_name}] Local calibration scoring {len(calib_local_pairs_full)} pairs "
                "(top-B shortlist + sampled pairs)"
            )

            _log(f"[{ds_name}] Fitting global calibrator")
            t0 = time.perf_counter()
            global_calibrator = fit_isotonic_from_pairs(
                scores_matrix=calib_sim,
                labels=calib_labels,
                pairs=sampled_pairs,
                min_pairs=cfg.calibration.min_pairs_per_channel,
            )
            _log(f"[{ds_name}] Global calibrator fit in {time.perf_counter() - t0:.1f}s")
            _save_calibrator(ds_out / "calib_global.pkl", global_calibrator)

            _log(f"[{ds_name}] Running wildlife-tools local calibration channels")
            t0 = time.perf_counter()
            wt_calib_raw = compute_wildlife_tools_matrices(
                wt_channels,
                meta_df=calib_df,
                root=dataset.root,
                pairs=calib_local_pairs_full,
                pre_transform=pre_transform,
            )
            _log(f"[{ds_name}] wildlife-tools channels done in {time.perf_counter() - t0:.1f}s")
            _log(f"[{ds_name}] Running Kornia local calibration channels")
            t0 = time.perf_counter()
            k_calib_raw = compute_kornia_matrices(
                kornia_channels,
                meta_df=calib_df,
                root=dataset.root,
                pairs=calib_local_pairs_full,
                pre_transform=pre_transform,
            )
            _log(f"[{ds_name}] Kornia channels done in {time.perf_counter() - t0:.1f}s")
            local_calib_raw = {**wt_calib_raw, **k_calib_raw}

            for name, raw_mat in local_calib_raw.items():
                _log(f"[{ds_name}] Fitting local calibrator: {name}")
                t0 = time.perf_counter()
                cal = fit_isotonic_from_pairs(
                    scores_matrix=raw_mat,
                    labels=calib_labels,
                    pairs=sampled_pairs,
                    min_pairs=cfg.calibration.min_pairs_per_channel,
                )
                local_calibrators[name] = cal
                _save_calibrator(ds_out / f"calib_{name}.pkl", cal)
                _log(f"[{ds_name}] Local calibrator {name} fit in {time.perf_counter() - t0:.1f}s")

            _log(f"[{ds_name}] Calibration stage complete in {time.perf_counter() - t_stage:.1f}s")
        else:
            _log("Calibration skipped (insufficient labeled data).")

        # -----------------------------
        # Validation stage
        # -----------------------------
        weights: dict[str, float] = {}
        alpha = float(cfg.fusion.alpha_initial)
        backend = "agglo"
        agglo_thr = float(cfg.clustering.agglo_threshold_grid[0])
        val_metrics: dict[str, float] = {}

        if len(val_df) >= 16 and val_df["identity"].nunique() >= 4:
            _log(f"[{ds_name}] Validation stage started")
            t_stage = time.perf_counter()
            y_val = val_df["identity"].astype(str).values
            y_val_int, _ = pd.factorize(y_val)

            _log(f"[{ds_name}] Computing validation global similarity")
            t0 = time.perf_counter()
            val_global_raw, _ = compute_global_similarity(
                val_df,
                root=dataset.root,
                pipes=global_pipes,
                pre_transform=pre_transform,
            )
            _log(f"[{ds_name}] Validation global similarity done in {time.perf_counter() - t0:.1f}s")
            val_global = apply_calibrator(val_global_raw, global_calibrator)

            _log(f"[{ds_name}] Building validation KNN graph")
            t0 = time.perf_counter()
            val_knn_idx, val_knn_scores = build_knn_from_similarity(val_global, k=cfg.retrieval.k)
            val_pairs = build_pairs_from_knn(val_knn_idx, mutual=cfg.retrieval.mutual_knn)
            val_pairs_n = len(val_pairs)
            val_connectivity = build_connectivity_from_pairs(len(val_df), val_pairs)
            _log(f"[{ds_name}] Validation KNN graph done in {time.perf_counter() - t0:.1f}s with {len(val_pairs)} pairs")
            val_knn_topb, _, b_val = top_b_from_knn(val_knn_idx, val_knn_scores, b=cfg.retrieval.b)
            b_effective = b_val
            val_local_pairs = build_pairs_from_knn(val_knn_topb, mutual=cfg.retrieval.mutual_knn)
            val_local_pairs_n = len(val_local_pairs)
            _log(
                f"[{ds_name}] Validation local shortlist built (b={b_val}) with {val_local_pairs_n} pairs"
            )
            np.save(ds_out / "val_knn_indices.npy", val_knn_idx)
            np.save(ds_out / "val_knn_scores.npy", val_knn_scores)

            _log(f"[{ds_name}] Running wildlife-tools validation channels")
            t0 = time.perf_counter()
            wt_val_raw = compute_wildlife_tools_matrices(
                wt_channels,
                meta_df=val_df,
                root=dataset.root,
                pairs=val_local_pairs,
                pre_transform=pre_transform,
            )
            _log(f"[{ds_name}] wildlife-tools validation channels done in {time.perf_counter() - t0:.1f}s")
            _log(f"[{ds_name}] Running Kornia validation channels")
            t0 = time.perf_counter()
            k_val_raw = compute_kornia_matrices(
                kornia_channels,
                meta_df=val_df,
                root=dataset.root,
                pairs=val_local_pairs,
                pre_transform=pre_transform,
            )
            _log(f"[{ds_name}] Kornia validation channels done in {time.perf_counter() - t0:.1f}s")
            val_local_raw = {**wt_val_raw, **k_val_raw}
            val_local = _apply_local_calibrators(
                raw_mats=val_local_raw,
                calibrators=local_calibrators,
                dataset_name=ds_name,
                stage="validation",
            )

            if val_local:
                fusion_method = str(cfg.fusion.method).strip().lower()
                if fusion_method == "powell_linear":
                    _log(f"[{ds_name}] Optimizing fusion weights over {len(val_local)} local channels")
                    t0 = time.perf_counter()
                    objective_connectivity = (
                        val_connectivity if cfg.fusion.use_connectivity_in_objective else None
                    )
                    weights, alpha, ari_agglo_tuned, agglo_thr = optimize_weights_powell(
                        global_sim01=val_global,
                        channel_matrices=val_local,
                        labels_int=y_val_int,
                        threshold_grid=cfg.clustering.agglo_threshold_grid,
                        alpha_initial=cfg.fusion.alpha_initial,
                        optimize_alpha=cfg.fusion.optimize_alpha,
                        alpha_min=cfg.fusion.alpha_min,
                        alpha_max=cfg.fusion.alpha_max,
                        weight_floor=cfg.fusion.weight_floor,
                        entropy_reg=cfg.fusion.entropy_reg,
                        num_restarts=cfg.fusion.num_restarts,
                        seed=cfg.experiment.seed,
                        connectivity=objective_connectivity,
                    )
                    _log(f"[{ds_name}] Fusion weight optimization done in {time.perf_counter() - t0:.1f}s")
                    fused_val = combine_global_local(val_global, val_local, weights=weights, alpha=alpha)
                elif fusion_method in {"equal_average", "wildfusion_average"}:
                    alpha = float(cfg.fusion.alpha_initial)
                    weights = {}
                    ari_agglo_tuned = 0.0
                    _log(
                        f"[{ds_name}] Using equal-average fusion (alpha={alpha:.3f}) over {len(val_local)} local channels"
                    )
                    fused_val = combine_global_local(val_global, val_local, weights=weights, alpha=alpha)
                else:
                    raise ValueError(
                        f"Unsupported fusion.method='{cfg.fusion.method}'. "
                        "Use 'powell_linear' or 'equal_average'."
                    )

                _log(f"[{ds_name}] Tuning agglomerative threshold")
                t0 = time.perf_counter()
                ari_agglo, agglo_thr = tune_agglo_threshold(
                    fused_val,
                    y_val_int,
                    cfg.clustering.agglo_threshold_grid,
                    connectivity=val_connectivity,
                )
                if fusion_method != "powell_linear":
                    ari_agglo_tuned = float(ari_agglo)
                _log(f"[{ds_name}] Agglomerative tuning done in {time.perf_counter() - t0:.1f}s")

                val_pred = cluster_with_agglomerative(fused_val, agglo_thr, connectivity=val_connectivity)
                ari_final = adjusted_rand_score(y_val_int, val_pred)
                p_pair, r_pair, f1_pair = pairwise_f1(y_val_int, val_pred)
                p_b3, r_b3, f1_b3 = bcubed_f1(y_val_int, val_pred)

                val_metrics = {
                    "ari_agglo": float(ari_agglo),
                    "ari_agglo_tuned": float(ari_agglo_tuned),
                    "ari_selected": float(ari_final),
                    "pairwise_precision": float(p_pair),
                    "pairwise_recall": float(r_pair),
                    "pairwise_f1": float(f1_pair),
                    "bcubed_precision": float(p_b3),
                    "bcubed_recall": float(r_b3),
                    "bcubed_f1": float(f1_b3),
                }
                _log(
                    f"[{ds_name}] Validation metrics: ari_selected={val_metrics['ari_selected']:.4f} backend={backend}"
                )
            else:
                _log("No local channels produced validation scores; using global-only clustering.")
                weights = {}
                fused_val = val_global
                ari_agglo, agglo_thr = tune_agglo_threshold(
                    fused_val,
                    y_val_int,
                    cfg.clustering.agglo_threshold_grid,
                    connectivity=val_connectivity,
                )
                backend = "agglo"
                val_metrics = {"ari_agglo": float(ari_agglo), "ari_selected": float(ari_agglo)}

            _log(f"[{ds_name}] Validation stage complete in {time.perf_counter() - t_stage:.1f}s")
        else:
            _log("Validation tuning skipped (insufficient labeled data).")

        # -----------------------------
        # Test stage
        # -----------------------------
        _log(f"[{ds_name}] Test stage started")
        t_stage = time.perf_counter()

        _log(f"[{ds_name}] Computing test global similarity")
        t0 = time.perf_counter()
        test_global_raw, _ = compute_global_similarity(
            test_df,
            root=dataset.root,
            pipes=global_pipes,
            pre_transform=pre_transform,
        )
        _log(f"[{ds_name}] Test global similarity done in {time.perf_counter() - t0:.1f}s")
        test_global = apply_calibrator(test_global_raw, global_calibrator)

        _log(f"[{ds_name}] Building test KNN graph")
        t0 = time.perf_counter()
        test_knn_idx, test_knn_scores = build_knn_from_similarity(test_global, k=cfg.retrieval.k)
        test_pairs = build_pairs_from_knn(test_knn_idx, mutual=cfg.retrieval.mutual_knn)
        test_pairs_n = len(test_pairs)
        test_connectivity = build_connectivity_from_pairs(len(test_df), test_pairs)
        _log(f"[{ds_name}] Test KNN graph done in {time.perf_counter() - t0:.1f}s with {len(test_pairs)} pairs")
        test_knn_topb, _, b_test = top_b_from_knn(test_knn_idx, test_knn_scores, b=cfg.retrieval.b)
        b_effective = b_test
        test_local_pairs = build_pairs_from_knn(test_knn_topb, mutual=cfg.retrieval.mutual_knn)
        test_local_pairs_n = len(test_local_pairs)
        _log(f"[{ds_name}] Test local shortlist built (b={b_test}) with {test_local_pairs_n} pairs")
        np.save(ds_out / "test_knn_indices.npy", test_knn_idx)
        np.save(ds_out / "test_knn_scores.npy", test_knn_scores)

        _log(f"[{ds_name}] Running wildlife-tools test channels")
        t0 = time.perf_counter()
        wt_test_raw = compute_wildlife_tools_matrices(
            wt_channels,
            meta_df=test_df,
            root=dataset.root,
            pairs=test_local_pairs,
            pre_transform=pre_transform,
        )
        _log(f"[{ds_name}] wildlife-tools test channels done in {time.perf_counter() - t0:.1f}s")
        _log(f"[{ds_name}] Running Kornia test channels")
        t0 = time.perf_counter()
        k_test_raw = compute_kornia_matrices(
            kornia_channels,
            meta_df=test_df,
            root=dataset.root,
            pairs=test_local_pairs,
            pre_transform=pre_transform,
        )
        _log(f"[{ds_name}] Kornia test channels done in {time.perf_counter() - t0:.1f}s")
        test_local = _apply_local_calibrators(
            raw_mats={**wt_test_raw, **k_test_raw},
            calibrators=local_calibrators,
            dataset_name=ds_name,
            stage="test",
        )

        if not weights and test_local:
            weights = _equal_weights(sorted(test_local))

        fused_test = combine_global_local(test_global, test_local, weights=weights, alpha=alpha)

        pred = cluster_with_agglomerative(fused_test, threshold=agglo_thr, connectivity=test_connectivity)

        pred_frame = build_prediction_frame(test_df, pred, ds_name)
        pred_frames.append(pred_frame)

        pred_frame.to_csv(ds_out / "clusters.csv", index=False)
        diag = {
            "dataset": ds_name,
            "n_train": int(len(train_df)),
            "n_test": int(len(test_df)),
            "n_calib": int(len(calib_df)),
            "n_val": int(len(val_df)),
            "n_channels_wt": int(len(wt_channels)),
            "n_channels_kornia": int(len(kornia_channels)),
            "retrieval": {
                "k": int(cfg.retrieval.k),
                "b_local": int(b_effective),
                "mutual_knn": bool(cfg.retrieval.mutual_knn),
            },
            "preprocessing": {
                "mode": preprocess_mode,
                "black_threshold": int(cfg.preprocessing.black_threshold),
                "black_padding": int(cfg.preprocessing.black_padding),
            },
            "pair_counts": {
                "calib_knn_pairs": int(calib_pairs_n),
                "calib_local_pairs": int(calib_local_pairs_n),
                "val_knn_pairs": int(val_pairs_n),
                "val_local_pairs": int(val_local_pairs_n),
                "test_knn_pairs": int(test_pairs_n),
                "test_local_pairs": int(test_local_pairs_n),
            },
            "dataset_caps": {
                "calib_max_per_id": int(caps.calib_max_per_id),
                "calib_max_total": int(caps.calib_max_total),
                "val_max_per_id": int(caps.val_max_per_id),
                "val_max_total": int(caps.val_max_total),
            },
            "backend": backend,
            "fusion_method": str(cfg.fusion.method),
            "alpha": float(alpha),
            "agglo_threshold": float(agglo_thr),
            "weights": {k: float(v) for k, v in sorted(weights.items())},
            "graph": graph_stats(len(test_df), test_pairs),
            "val": val_metrics,
        }
        write_json(ds_out / "diagnostics.json", diag)
        summary[ds_name] = diag
        _log(
            f"[{ds_name}] Test stage complete in {time.perf_counter() - t_stage:.1f}s; "
            f"backend={backend}, clusters={pred_frame['cluster'].nunique()}"
        )

    write_json(out_root / "summary.json", summary)
    missing_cluster_label = "cluster_error_0" if partial_submission else None
    if partial_submission:
        _log(
            "Partial-dataset run detected; filling missing submission rows with "
            "cluster_error_0 (not suitable for final submissions)."
        )
    submission_path = write_submission(
        sample,
        pred_frames,
        out_root / "submission.csv",
        missing_cluster_label=missing_cluster_label,
    )
    _log(f"Done. Wrote submission: {submission_path}")
    return submission_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AnimalCLEF 2026 clustering pipeline")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional override for cfg.logging.save_dir",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.output_dir:
        cfg.logging.save_dir = str(Path(args.output_dir).expanduser())
    run_pipeline(cfg)


if __name__ == "__main__":
    main()
