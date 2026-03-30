from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from animalclef_pipeline.config import load_config
from animalclef_pipeline.data import list_dataset_bundles, load_competition_metadata
from animalclef_pipeline.dataset_split import prepare_dataset_split
from animalclef_pipeline.embed.pipeline import build_global_pipelines
from animalclef_pipeline.stages import run_embedding
from animalclef_pipeline.stages.shortlist_stage import run_shortlist


def shortlist_recall_stats(pairs: list[tuple[int, int]], labels: pd.Series) -> pd.DataFrame:
    n = int(labels.shape[0])
    label_arr = labels.astype(object).to_numpy()
    adjacency: dict[int, list[int]] = {i: [] for i in range(n)}
    for a, b in pairs:
        adjacency[int(a)].append(int(b))
        adjacency[int(b)].append(int(a))

    rows: list[dict[str, object]] = []
    for i in range(n):
        qlab = str(label_arr[i])
        shortlist = adjacency.get(i, [])
        known = qlab.strip().lower() not in {"", "nan", "none", "unknown"}
        if not known:
            rows.append(
                {
                    "query_index": i,
                    "shortlist_size": int(len(shortlist)),
                    "has_true_in_shortlist": False,
                    "first_true_rank": -1,
                }
            )
            continue

        first_rank = -1
        for rank, j in enumerate(shortlist, start=1):
            if j != i and str(label_arr[j]) == qlab:
                first_rank = rank
                break
        rows.append(
            {
                "query_index": i,
                "shortlist_size": int(len(shortlist)),
                "has_true_in_shortlist": bool(first_rank > 0),
                "first_true_rank": int(first_rank),
            }
        )
    return pd.DataFrame(rows)


def _use_identity_grouped_cv(cfg) -> bool:
    strategy = str(cfg.data.split_strategy).strip().lower()
    if strategy in {"identity_group_kfold", "identity_kfold", "group_kfold", "kfold"}:
        return True
    if strategy in {"single_holdout", "holdout", "single"}:
        return False
    raise ValueError(
        f"Unsupported data.split_strategy='{cfg.data.split_strategy}'. "
        "Use 'identity_group_kfold' or 'single_holdout'."
    )


def compute_variant_shortlist_stats(config_path: Path, *, dataset_name: str, out_dir: Path) -> dict[str, object]:
    cfg = load_config(config_path)
    dataset, meta, _ = load_competition_metadata(cfg.data.root_dir)
    bundles = {bundle.name: bundle for bundle in list_dataset_bundles(meta, include=[dataset_name])}
    if dataset_name not in bundles:
        raise RuntimeError(f"Dataset '{dataset_name}' not found in metadata for {config_path}")

    split_state = prepare_dataset_split(
        cfg=cfg,
        bundle=bundles[dataset_name],
        out_root=out_dir / "_scratch_split",
        use_identity_cv=_use_identity_grouped_cv(cfg),
    )
    pipes = build_global_pipelines(cfg.global_model, device=cfg.runtime.device)
    sim = run_embedding(
        cfg=cfg,
        dataset_name=dataset_name,
        meta_df=split_state.val_df,
        root=dataset.root,
        pipes=pipes,
        view_modes=split_state.global_view_modes,
        pool_method=split_state.global_view_pool,
    )
    shortlist = run_shortlist(
        sim,
        k=cfg.retrieval.k,
        b=cfg.retrieval.b,
        mutual_knn=cfg.retrieval.mutual_knn,
        rerank_cfg=cfg.retrieval.rerank,
        with_connectivity=False,
    )
    stats_df = shortlist_recall_stats(shortlist.local_pairs, split_state.val_df["identity"])
    tag = config_path.stem
    stats_path = out_dir / f"{tag}_shortlist_recall.csv"
    stats_df.to_csv(stats_path, index=False)

    hits = stats_df.loc[stats_df["has_true_in_shortlist"]]
    summary = {
        "config_path": str(config_path),
        "tag": tag,
        "global_resize_mode": str(cfg.global_.resize_mode),
        "queries": int(len(stats_df)),
        "shortlist_pairs": int(len(shortlist.local_pairs)),
        "knn_pairs": int(len(shortlist.pairs)),
        "hit_rate": float(stats_df["has_true_in_shortlist"].mean()) if len(stats_df) else 0.0,
        "median_first_true_rank": (
            float(hits["first_true_rank"].median()) if not hits.empty else None
        ),
        "mean_first_true_rank": (
            float(hits["first_true_rank"].mean()) if not hits.empty else None
        ),
        "csv_path": str(stats_path),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config-a",
        type=Path,
        default=Path("experiments/02-preprocessing/005-salamander-spot-baseline-comparison/config.yaml"),
    )
    parser.add_argument(
        "--config-b",
        type=Path,
        default=Path(
            "experiments/02-preprocessing/005-salamander-spot-baseline-comparison/configs/megadescriptor-pad.yaml"
        ),
    )
    parser.add_argument("--dataset", default="SalamanderID2025")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(
            "experiments/02-preprocessing/005-salamander-spot-baseline-comparison/artifacts/shortlist-recall-global-compare"
        ),
    )
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    a = compute_variant_shortlist_stats(args.config_a, dataset_name=args.dataset, out_dir=out_dir)
    b = compute_variant_shortlist_stats(args.config_b, dataset_name=args.dataset, out_dir=out_dir)
    comparison = {
        "dataset": args.dataset,
        "variant_a": a,
        "variant_b": b,
        "delta_b_minus_a": {
            "hit_rate": float(b["hit_rate"]) - float(a["hit_rate"]),
            "median_first_true_rank": (
                None
                if a["median_first_true_rank"] is None or b["median_first_true_rank"] is None
                else float(b["median_first_true_rank"]) - float(a["median_first_true_rank"])
            ),
            "mean_first_true_rank": (
                None
                if a["mean_first_true_rank"] is None or b["mean_first_true_rank"] is None
                else float(b["mean_first_true_rank"]) - float(a["mean_first_true_rank"])
            ),
            "shortlist_pairs": int(b["shortlist_pairs"]) - int(a["shortlist_pairs"]),
            "knn_pairs": int(b["knn_pairs"]) - int(a["knn_pairs"]),
        },
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
