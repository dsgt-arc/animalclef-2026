#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    experiment_dir = script_dir.parent
    parser = argparse.ArgumentParser(
        description=(
            "Audit how many validation shortlist edges survive the selected "
            "connected-components threshold for each sweep setting."
        )
    )
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        default=experiment_dir,
        help="Experiment directory containing results.md and artifacts/.",
    )
    parser.add_argument(
        "--reference-setting",
        type=str,
        default="k050-mutual-on",
        help="Setting used for edge-set Jaccard comparisons.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional JSON output path. Defaults to <experiment-dir>/threshold_retention_audit.json.",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Optional Markdown output path. Defaults to <experiment-dir>/threshold_retention_audit.md.",
    )
    return parser.parse_args()


def load_registry(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_pairs(indices: np.ndarray, *, mutual: bool) -> set[tuple[int, int]]:
    if indices.ndim != 2:
        raise ValueError(f"indices must be rank-2, got shape={indices.shape}")

    n = int(indices.shape[0])
    pair_set: set[tuple[int, int]] = set()
    if mutual:
        neighbor_sets = [set(map(int, indices[i].tolist())) for i in range(n)]
        for i in range(n):
            for j_raw in indices[i]:
                j = int(j_raw)
                if i == j or i not in neighbor_sets[j]:
                    continue
                a, b = (i, j) if i < j else (j, i)
                pair_set.add((a, b))
    else:
        for i in range(n):
            for j_raw in indices[i]:
                j = int(j_raw)
                if i == j:
                    continue
                a, b = (i, j) if i < j else (j, i)
                pair_set.add((a, b))
    return pair_set


def build_pair_score_lookup(indices: np.ndarray, scores: np.ndarray) -> dict[tuple[int, int], float]:
    if indices.shape != scores.shape:
        raise ValueError(
            "indices and scores must have matching shapes, "
            f"got {indices.shape} and {scores.shape}"
        )

    out: dict[tuple[int, int], float] = {}
    n = int(indices.shape[0])
    for i in range(n):
        for j_raw, score_raw in zip(indices[i], scores[i]):
            j = int(j_raw)
            if i == j:
                continue
            a, b = (i, j) if i < j else (j, i)
            score = float(score_raw)
            prev = out.get((a, b))
            if prev is None or score > prev:
                out[(a, b)] = score
    return out


def connected_component_count(n_nodes: int, edges: set[tuple[int, int]]) -> int:
    parent = list(range(n_nodes))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        root_a = find(a)
        root_b = find(b)
        if root_a != root_b:
            parent[root_b] = root_a

    for a, b in edges:
        union(a, b)

    return len({find(i) for i in range(n_nodes)})


def jaccard(a: set[tuple[int, int]], b: set[tuple[int, int]]) -> float:
    if not a and not b:
        return 1.0
    return float(len(a & b) / len(a | b))


def build_report(*, experiment_dir: Path, reference_setting: str) -> dict[str, Any]:
    registry_path = experiment_dir / "artifacts" / "experiment_registry.jsonl"
    registry = load_registry(registry_path)
    settings = [
        entry["experiment_name"].removeprefix("001-k-mutual-components-")
        for entry in registry
    ]
    if reference_setting not in settings:
        raise ValueError(
            f"Reference setting '{reference_setting}' not found. Available settings: {settings}"
        )

    datasets = ["LynxID2025", "SalamanderID2025", "SeaTurtleID2022"]
    by_setting = {
        entry["experiment_name"].removeprefix("001-k-mutual-components-"): entry
        for entry in registry
    }

    dataset_reports: dict[str, Any] = {}
    for dataset in datasets:
        reference_edges: set[tuple[int, int]] | None = None
        rows: list[dict[str, Any]] = []
        for setting in settings:
            entry = by_setting[setting]
            summary = entry["summary"][dataset]
            artifact_dir = experiment_dir / "artifacts" / setting / dataset
            indices = np.load(artifact_dir / "val_knn_indices.npy")
            scores = np.load(artifact_dir / "val_knn_scores.npy")
            threshold = float(summary["val"]["components_threshold"])
            mutual = bool(summary["retrieval"]["mutual_knn"])
            candidate_edges = build_pairs(indices, mutual=mutual)
            pair_scores = build_pair_score_lookup(indices, scores)
            kept_edges = {edge for edge in candidate_edges if pair_scores[edge] >= threshold}
            components = connected_component_count(int(indices.shape[0]), kept_edges)
            if setting == reference_setting:
                reference_edges = kept_edges
            rows.append(
                {
                    "setting": setting,
                    "k": int(summary["retrieval"]["k"]),
                    "mutual_knn": mutual,
                    "threshold": threshold,
                    "candidate_edges": int(len(candidate_edges)),
                    "kept_edges": int(len(kept_edges)),
                    "kept_rate": float(len(kept_edges) / max(1, len(candidate_edges))),
                    "full_val_components": int(components),
                    "kept_edge_set": kept_edges,
                }
            )

        assert reference_edges is not None
        for row in rows:
            row["same_as_reference"] = bool(row["kept_edge_set"] == reference_edges)
            row["jaccard_vs_reference"] = jaccard(row["kept_edge_set"], reference_edges)
            row.pop("kept_edge_set")

        kept_counts = [row["kept_edges"] for row in rows]
        component_counts = [row["full_val_components"] for row in rows]
        dataset_reports[dataset] = {
            "summary": {
                "reference_setting": reference_setting,
                "reference_kept_edges": next(
                    row["kept_edges"] for row in rows if row["setting"] == reference_setting
                ),
                "identical_edge_sets_all_settings": all(row["same_as_reference"] for row in rows),
                "identical_component_counts_all_settings": len(set(component_counts)) == 1,
                "min_kept_edges": min(kept_counts),
                "max_kept_edges": max(kept_counts),
                "component_count": component_counts[0],
            },
            "settings": rows,
        }

    return {
        "experiment_dir": str(experiment_dir),
        "registry_path": str(registry_path),
        "reference_setting": reference_setting,
        "datasets": dataset_reports,
    }


def fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def build_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Threshold Retention Audit")
    lines.append("")
    lines.append(f"Experiment dir: `{report['experiment_dir']}`")
    lines.append(f"Reference setting: `{report['reference_setting']}`")
    lines.append("")
    lines.append("This audit reconstructs the thresholded validation graph from the saved")
    lines.append("`val_knn_indices.npy` and `val_knn_scores.npy` artifacts for each setting.")
    lines.append("")

    for dataset, dataset_report in report["datasets"].items():
        summary = dataset_report["summary"]
        lines.append(f"## {dataset}")
        lines.append("")
        lines.append(
            f"- identical edge sets in all settings: `{summary['identical_edge_sets_all_settings']}`"
        )
        lines.append(
            f"- identical full-val component count in all settings: `{summary['identical_component_counts_all_settings']}`"
        )
        lines.append(
            f"- kept edges range: `{summary['min_kept_edges']}` -> `{summary['max_kept_edges']}`"
        )
        lines.append(
            f"- full-val connected components: `{summary['component_count']}`"
        )
        lines.append("")
        lines.append(
            "| Setting | k | mutual_knn | Threshold | Candidate Edges | Kept Edges | Kept Rate | Full-val Components | Same as Ref | Jaccard vs Ref |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |")
        for row in dataset_report["settings"]:
            lines.append(
                "| "
                + " | ".join(
                    [
                        f"`{row['setting']}`",
                        str(row["k"]),
                        str(row["mutual_knn"]).lower(),
                        fmt(row["threshold"]),
                        str(row["candidate_edges"]),
                        str(row["kept_edges"]),
                        fmt(row["kept_rate"]),
                        str(row["full_val_components"]),
                        str(row["same_as_reference"]),
                        fmt(row["jaccard_vs_reference"]),
                    ]
                )
                + " |"
            )
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    experiment_dir = args.experiment_dir.expanduser().resolve()
    report = build_report(
        experiment_dir=experiment_dir,
        reference_setting=str(args.reference_setting),
    )
    output_json = (
        args.output_json.expanduser().resolve()
        if args.output_json is not None
        else experiment_dir / "threshold_retention_audit.json"
    )
    output_md = (
        args.output_md.expanduser().resolve()
        if args.output_md is not None
        else experiment_dir / "threshold_retention_audit.md"
    )
    output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    output_md.write_text(build_markdown(report) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output_json": str(output_json),
                "output_md": str(output_md),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
