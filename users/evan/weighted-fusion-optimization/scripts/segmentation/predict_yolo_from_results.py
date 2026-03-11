#!/usr/bin/env python3
from __future__ import annotations

"""
Run YOLO segmentation prediction using the best checkpoint referenced in a results markdown.

Example:
PYTHONPATH=src python scripts/segmentation/predict_yolo_from_results.py \
  --results-md experiments/salamander-seg/003-yolo-seg-train/results.md \
  --manifest experiments/salamander-seg/001-sam3-pseudolabel/artifacts/manifests/test_all.csv \
  --data-root ~/scratch/animalclef2026 \
  --project experiments/salamander-seg/003-yolo-seg-train/artifacts/visuals \
  --conf 0.25 --iou 0.60 --imgsz 640 --device 0
"""

import argparse
import json
import re
from pathlib import Path

import pandas as pd


def _resolve_path(path_value: str) -> Path:
    p = Path(path_value).expanduser()
    if p.is_absolute():
        return p.resolve()
    return (Path.cwd() / p).resolve()


def _candidate_checkpoints_from_results(text: str) -> list[str]:
    # Prefer explicit refresh block if present.
    latest = re.findall(r"Latest checkpoint:\s*`([^`\n]+?/weights/best\.pt)`", text)
    all_paths = re.findall(r"`([^`\n]+?/weights/best\.pt)`", text)
    ordered = latest + all_paths

    out: list[str] = []
    seen: set[str] = set()
    for path in ordered:
        if path in seen:
            continue
        seen.add(path)
        out.append(path)
    return out


def _select_weights_from_results(results_md: Path) -> Path:
    text = results_md.read_text(encoding="utf-8")
    candidates = _candidate_checkpoints_from_results(text)
    if not candidates:
        raise RuntimeError(f"No checkpoint candidates found in {results_md}")

    existing: list[Path] = []
    for raw in candidates:
        p = _resolve_path(raw)
        if p.exists():
            existing.append(p)

    if not existing:
        raise FileNotFoundError(
            "Found checkpoint candidates in results.md but none exist on disk. "
            f"Candidates: {candidates}"
        )

    # Prefer YOLO26 checkpoints, then newest file mtime.
    existing.sort(
        key=lambda p: (
            0 if "yolo26" in str(p).lower() else 1,
            -p.stat().st_mtime,
        )
    )
    return existing[0]


def _build_source_list_from_manifest(
    manifest_path: Path,
    data_root: Path,
    source_col: str,
    out_txt: Path,
) -> tuple[Path, int]:
    df = pd.read_csv(manifest_path)
    if source_col not in df.columns:
        raise ValueError(f"Manifest missing required column '{source_col}': {manifest_path}")

    sources = [(data_root / str(p)).resolve() for p in df[source_col].tolist()]
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text("\n".join(str(p) for p in sources), encoding="utf-8")
    return out_txt, len(sources)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict YOLO segmentation using best checkpoint from results.md")
    parser.add_argument(
        "--results-md",
        type=str,
        default="experiments/salamander-seg/003-yolo-seg-train/results.md",
        help="Results markdown that lists best checkpoints.",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="",
        help="Optional explicit checkpoint path. If unset, resolves from --results-md.",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default="experiments/salamander-seg/001-sam3-pseudolabel/artifacts/manifests/test_all.csv",
        help="CSV with relative image paths.",
    )
    parser.add_argument("--source-col", type=str, default="path", help="Manifest column with relative image paths.")
    parser.add_argument("--data-root", type=str, default="~/scratch/animalclef2026")
    parser.add_argument(
        "--source-list",
        type=str,
        default="experiments/salamander-seg/003-yolo-seg-train/artifacts/test_sources.txt",
        help="Output txt file listing absolute image paths for Ultralytics source.",
    )
    parser.add_argument(
        "--project",
        type=str,
        default="experiments/salamander-seg/003-yolo-seg-train/artifacts/visuals",
        help="Ultralytics project output directory.",
    )
    parser.add_argument("--name", type=str, default="", help="Run name. Default derives from weights+conf.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.60)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--exist-ok", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument(
        "--summary-json",
        type=str,
        default="",
        help="Optional path to write run summary JSON.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    try:
        from ultralytics import YOLO
    except Exception as exc:
        raise RuntimeError(
            "Ultralytics is not available. Install optional dependency, e.g. `uv sync --extra yolo`."
        ) from exc

    results_md = _resolve_path(args.results_md)
    if not results_md.exists():
        raise FileNotFoundError(f"results markdown not found: {results_md}")

    if args.weights.strip():
        weights = _resolve_path(args.weights)
    else:
        weights = _select_weights_from_results(results_md)
    if not weights.exists():
        raise FileNotFoundError(f"weights not found: {weights}")

    manifest_path = _resolve_path(args.manifest)
    data_root = _resolve_path(args.data_root)
    source_list = _resolve_path(args.source_list)
    source_path, n_sources = _build_source_list_from_manifest(
        manifest_path=manifest_path,
        data_root=data_root,
        source_col=str(args.source_col),
        out_txt=source_list,
    )

    project_dir = _resolve_path(args.project)
    project_dir.mkdir(parents=True, exist_ok=True)

    conf_tag = str(float(args.conf)).replace(".", "p")
    run_name = str(args.name).strip() or f"{weights.stem}-test-conf{conf_tag}"

    model = YOLO(str(weights))
    model.predict(
        source=str(source_path),
        task="segment",
        imgsz=int(args.imgsz),
        conf=float(args.conf),
        iou=float(args.iou),
        device=str(args.device),
        save=True,
        project=str(project_dir),
        name=run_name,
        exist_ok=bool(args.exist_ok),
        verbose=bool(args.verbose),
    )

    summary = {
        "results_md": str(results_md),
        "weights": str(weights),
        "manifest": str(manifest_path),
        "data_root": str(data_root),
        "source_list": str(source_path),
        "n_sources": int(n_sources),
        "project": str(project_dir),
        "run_name": run_name,
        "imgsz": int(args.imgsz),
        "conf": float(args.conf),
        "iou": float(args.iou),
        "device": str(args.device),
        "output_dir": str((project_dir / run_name).resolve()),
    }
    if args.summary_json.strip():
        out_summary = _resolve_path(args.summary_json)
        out_summary.parent.mkdir(parents=True, exist_ok=True)
        out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
