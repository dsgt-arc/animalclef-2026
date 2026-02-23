#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def _float_or_none(value):
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _cluster_stats(path: Path) -> tuple[int | None, int | None]:
    if not path.exists():
        return None, None

    counts: Counter[str] = Counter()
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cluster = row.get("cluster")
            if cluster is None:
                continue
            counts[str(cluster)] += 1

    if not counts:
        return 0, 0

    n_clusters = len(counts)
    n_singletons = sum(1 for v in counts.values() if v == 1)
    return n_clusters, n_singletons


def _collect_rows(root: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []

    for exp_dir in sorted(d for d in root.iterdir() if d.is_dir() and d.name[:3].isdigit()):
        artifacts_dir = exp_dir / "artifacts"
        if not artifacts_dir.exists():
            continue

        for run_dir in sorted(d for d in artifacts_dir.iterdir() if d.is_dir()):
            for ds_dir in sorted(d for d in run_dir.iterdir() if d.is_dir()):
                diag_path = ds_dir / "diagnostics.json"
                if not diag_path.exists():
                    continue

                with diag_path.open("r", encoding="utf-8") as f:
                    diag = json.load(f)

                val = diag.get("val", {}) if isinstance(diag.get("val"), dict) else {}
                n_clusters, n_singletons = _cluster_stats(ds_dir / "clusters.csv")

                rows.append(
                    {
                        "experiment_group": exp_dir.name,
                        "run_key": run_dir.name,
                        "dataset": ds_dir.name,
                        "ari_selected": _float_or_none(val.get("ari_selected")),
                        "pairwise_f1": _float_or_none(val.get("pairwise_f1")),
                        "bcubed_f1": _float_or_none(val.get("bcubed_f1")),
                        "agglo_threshold": _float_or_none(diag.get("agglo_threshold")),
                        "alpha": _float_or_none(diag.get("alpha")),
                        "n_clusters": n_clusters,
                        "n_singletons": n_singletons,
                    }
                )

    rows.sort(key=lambda r: (str(r["experiment_group"]), str(r["run_key"]), str(r["dataset"])))
    return rows


def _format_float(value: object) -> str:
    if value is None:
        return ""
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return ""


def _as_markdown(rows: list[dict[str, object]]) -> str:
    header = [
        "experiment_group",
        "run_key",
        "dataset",
        "ari_selected",
        "pairwise_f1",
        "bcubed_f1",
        "agglo_threshold",
        "alpha",
        "n_clusters",
        "n_singletons",
    ]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * len(header)) + " |",
    ]

    for row in rows:
        values = [
            str(row["experiment_group"]),
            str(row["run_key"]),
            str(row["dataset"]),
            _format_float(row["ari_selected"]),
            _format_float(row["pairwise_f1"]),
            _format_float(row["bcubed_f1"]),
            _format_float(row["agglo_threshold"]),
            _format_float(row["alpha"]),
            "" if row["n_clusters"] is None else str(row["n_clusters"]),
            "" if row["n_singletons"] is None else str(row["n_singletons"]),
        ]
        lines.append("| " + " | ".join(values) + " |")

    return "\n".join(lines)


def _as_csv(rows: list[dict[str, object]]) -> str:
    header = [
        "experiment_group",
        "run_key",
        "dataset",
        "ari_selected",
        "pairwise_f1",
        "bcubed_f1",
        "agglo_threshold",
        "alpha",
        "n_clusters",
        "n_singletons",
    ]

    from io import StringIO

    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=header)
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return buffer.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect per-dataset ARI tables from experiments/all artifacts.")
    parser.add_argument("--root", type=Path, default=Path("experiments/all"), help="Root directory to scan.")
    parser.add_argument("--format", choices=["md", "csv"], default="md", help="Output format.")
    parser.add_argument("--output", type=Path, default=None, help="Optional output file path.")
    args = parser.parse_args()

    rows = _collect_rows(args.root)
    if args.format == "csv":
        text = _as_csv(rows)
    else:
        text = _as_markdown(rows)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
