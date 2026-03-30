from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from ..config import PipelineConfig, load_config
from ..data import (
    build_identity_grouped_kfold_split,
    list_dataset_bundles,
    load_competition_metadata,
    make_calibration_subset,
)
from ..eval import (
    build_pair_benchmark_set,
    evaluate_pair_benchmark,
    save_pair_benchmark,
)
from ..embed.pipeline import build_global_pipelines
from ..match.kornia_backend import build_kornia_channels
from ..match.wildlife_backend import build_wildlife_tools_channels
from ..logging import log as _log
from ..preprocess import build_dataset_pre_transform, build_orientation_row_transform
from ..stages import (
    resolve_global_view_modes,
    resolve_multiview_pool,
    run_embedding,
    run_local_matching,
    run_shortlist,
)
from ..utils import ensure_dir, set_seed, write_json


def _use_identity_grouped_cv(cfg: PipelineConfig) -> bool:
    strategy = str(cfg.data.split_strategy).strip().lower()
    return strategy in {"identity_group_kfold", "identity_kfold", "group_kfold", "kfold"}


def run_pair_benchmark(
    cfg: PipelineConfig,
    *,
    output_dir: str | Path | None = None,
) -> Path:
    cfg.validate()
    set_seed(cfg.experiment.seed)
    out_root = ensure_dir(
        Path(output_dir).expanduser()
        if output_dir is not None
        else Path(cfg.logging.save_dir).expanduser() / "pair_benchmark"
    )

    _log("Loading AnimalCLEF2026 metadata for pair benchmark...")
    dataset, meta, _ = load_competition_metadata(cfg.data.root_dir)
    bundles = list_dataset_bundles(meta, include=cfg.data.datasets)
    if not bundles:
        raise RuntimeError("No datasets selected. Check config.data.datasets")

    _log("Building global pipelines...")
    global_pipes = build_global_pipelines(cfg.global_model, device=cfg.runtime.device)
    if bool(cfg.local.skip_matching):
        wt_channels = {}
        kornia_channels = {}
    else:
        wt_channels = build_wildlife_tools_channels(cfg.local, device=cfg.runtime.device)
        kornia_channels = build_kornia_channels(cfg.local, device=cfg.runtime.device)

    use_identity_cv = _use_identity_grouped_cv(cfg)
    summary: dict[str, dict[str, object]] = {}

    for bundle in bundles:
        ds_name = bundle.name
        ds_out = ensure_dir(out_root / ds_name)
        shared_cache_root = Path(cfg.logging.save_dir).expanduser() / ds_name
        _log(f"=== Pair benchmark dataset: {ds_name} ===")

        labeled_train = bundle.train_df.dropna(subset=["identity"]).copy()
        if labeled_train.empty:
            _log(f"[{ds_name}] no labeled rows; skipping")
            continue

        train_dev_df = labeled_train
        if use_identity_cv:
            cv_seed = int(cfg.data.cv_seed) if cfg.data.cv_seed is not None else int(cfg.experiment.seed)
            fold = build_identity_grouped_kfold_split(
                labeled_df=labeled_train,
                n_splits=int(cfg.data.cv_n_splits),
                fold_index=int(cfg.data.cv_fold_index),
                seed=cv_seed,
                group_col="identity",
            )
            train_dev_df = fold.train_dev_df

        caps = cfg.data.caps_for_dataset(ds_name)
        bench_df = make_calibration_subset(
            train_dev_df,
            max_per_id=caps.calib_max_per_id,
            max_total=caps.calib_max_total,
            seed=cfg.experiment.seed,
            min_images_per_identity=2,
        )
        if len(bench_df) < 12 or bench_df["identity"].nunique() < 2:
            _log(f"[{ds_name}] insufficient labeled rows for pair benchmark; skipping")
            continue

        pre_transform = build_dataset_pre_transform(
            cfg.preprocessing,
            ds_name,
            runtime_device=cfg.runtime.device,
        )
        global_row_transform = build_orientation_row_transform(
            cfg.preprocessing,
            ds_name,
            apply_to="global",
        )
        local_row_transform = build_orientation_row_transform(
            cfg.preprocessing,
            ds_name,
            apply_to="local",
        )
        view_modes = resolve_global_view_modes(cfg, ds_name)
        pool_method = resolve_multiview_pool(cfg.preprocessing.multiview_pool)

        _log(f"[{ds_name}] Computing global similarity for pair benchmark")
        global_sim = run_embedding(
            cfg=cfg,
            dataset_name=ds_name,
            meta_df=bench_df,
            root=dataset.root,
            pipes=global_pipes,
            view_modes=view_modes,
            pool_method=pool_method,
            row_transform=global_row_transform,
        )
        shortlist = run_shortlist(
            global_sim,
            k=cfg.retrieval.k,
            b=cfg.retrieval.b,
            mutual_knn=cfg.retrieval.mutual_knn,
            rerank_cfg=cfg.retrieval.rerank,
            with_connectivity=False,
        )

        labels = bench_df["identity"].astype(str).to_numpy()
        pairs, pair_labels, pair_meta = build_pair_benchmark_set(
            labels=labels,
            candidate_pairs=shortlist.pairs,
            positives_per_id=max(4, int(cfg.calibration.positive_pairs_per_id)),
            hard_negative_ratio=float(cfg.calibration.hard_negative_ratio),
            seed=int(cfg.experiment.seed),
        )
        save_pair_benchmark(
            ds_out / "pair_benchmark.npz",
            pairs,
            pair_labels,
            metadata=pair_meta,
        )

        matcher_scores: dict[str, np.ndarray] = {"global": global_sim}
        matcher_runtime_seconds: dict[str, float] = {}

        if wt_channels or kornia_channels:
            _log(f"[{ds_name}] Computing local matcher scores for {len(pairs)} benchmark pairs")
            _log(f"[{ds_name}] Reusing local cache root for pair benchmark: {shared_cache_root}")
            t0 = time.perf_counter()
            local_raw = run_local_matching(
                ds_name=ds_name,
                stage="pair-benchmark",
                score_mode=cfg.local.match_score_mode,
                wt_channels=wt_channels,
                kornia_channels=kornia_channels,
                meta_df=bench_df,
                root=dataset.root,
                pairs=[(int(i), int(j)) for i, j in np.asarray(pairs).tolist()],
                pre_transform=pre_transform,
                row_transform=local_row_transform,
                salamander_spot_cfg=cfg.local.salamander_spot,
                runtime_device=cfg.runtime.device,
                local_resize_long_edge=cfg.local.local_resize_long_edge,
                cache_root=shared_cache_root,
            )
            elapsed = time.perf_counter() - t0
            matcher_scores.update(local_raw)
            if len(local_raw) == 1:
                only_name = next(iter(local_raw))
                matcher_runtime_seconds[only_name] = float(elapsed)
            elif len(local_raw) > 1:
                _log(
                    f"[{ds_name}] Pair-benchmark local timing covered {len(local_raw)} channels in one run; "
                    "per-channel runtime will be omitted because the aggregate wall time cannot be "
                    "attributed accurately."
                )

        metrics = evaluate_pair_benchmark(
            pairs=pairs,
            pair_labels=pair_labels,
            matcher_scores=matcher_scores,
            matcher_runtime_seconds=matcher_runtime_seconds if matcher_runtime_seconds else None,
        )
        write_json(ds_out / "pair_benchmark_metrics.json", metrics)

        summary[ds_name] = {
            "n_images": int(len(bench_df)),
            "n_identities": int(bench_df["identity"].nunique()),
            "n_pairs": int(np.asarray(pairs).shape[0]),
            "matchers": sorted(metrics.keys()),
            "local_runtime_reporting": (
                "exact_single_channel_only"
                if len(matcher_runtime_seconds) <= 1
                else "exact_single_channel_only"
            ),
            "pair_meta": pair_meta,
            "retrieval": {
                "k": int(cfg.retrieval.k),
                "b_local": int(shortlist.b_effective),
                "mutual_knn": bool(cfg.retrieval.mutual_knn),
                "rerank": dict(shortlist.rerank_metadata),
            },
        }
        _log(
            f"[{ds_name}] Pair benchmark complete: n_pairs={summary[ds_name]['n_pairs']} "
            f"matchers={len(metrics)}"
        )

    write_json(out_root / "pair_benchmark_summary.json", summary)
    _log(f"Pair benchmark outputs written to {out_root}")
    return out_root


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build/evaluate pair benchmark set")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--output-dir", type=str, default=None, help="Optional output override")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    run_pair_benchmark(cfg, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
