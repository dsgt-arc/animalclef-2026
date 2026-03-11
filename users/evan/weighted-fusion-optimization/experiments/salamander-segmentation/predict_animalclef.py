#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps


EXPERIMENT_DIR = Path(__file__).resolve().parent
DEFAULT_PROJECT = (EXPERIMENT_DIR / "artifacts" / "animalclef_predictions").resolve()
DEFAULT_MANIFEST_DIR = (EXPERIMENT_DIR / "artifacts" / "manifests").resolve()
DEFAULT_LATEST_RUN_JSON = (EXPERIMENT_DIR / "artifacts" / "latest_train_run.json").resolve()


def _resolve_path(path_value: str) -> Path:
    path = Path(path_value).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (Path.cwd() / path).resolve()


def _resolve_latest_weights(explicit_weights: str) -> Path:
    if explicit_weights.strip():
        return _resolve_path(explicit_weights)

    if DEFAULT_LATEST_RUN_JSON.exists():
        payload = json.loads(DEFAULT_LATEST_RUN_JSON.read_text(encoding="utf-8"))
        best_checkpoint = str(payload.get("best_checkpoint", "")).strip()
        if best_checkpoint:
            candidate = _resolve_path(best_checkpoint)
            if candidate.exists():
                return candidate

    candidates = sorted(
        (EXPERIMENT_DIR / "artifacts" / "runs").glob("*/weights/best.pt"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if candidates:
        return candidates[0].resolve()

    raise FileNotFoundError(
        "No trained checkpoint found. Run train_yolo26.py first or pass --weights explicitly."
    )


def _resolve_predict_save_dir(model, results, project_dir: Path, requested_name: str) -> Path:
    predictor = getattr(model, "predictor", None)
    if predictor is not None:
        predictor_save_dir = getattr(predictor, "save_dir", None)
        if predictor_save_dir:
            return Path(predictor_save_dir).expanduser().resolve()

    if results:
        first_save_dir = getattr(results[0], "save_dir", None)
        if first_save_dir:
            return Path(first_save_dir).expanduser().resolve()

    return (project_dir / requested_name).resolve()


def _load_manifest(data_root: Path, dataset: str, split: str, limit: int, seed: int) -> pd.DataFrame:
    metadata_path = data_root / "metadata.csv"
    if not metadata_path.exists():
        raise FileNotFoundError(f"metadata.csv not found: {metadata_path}")

    meta = pd.read_csv(metadata_path)
    frame = meta[meta["dataset"].astype(str) == dataset].copy()
    if split != "all":
        frame = frame[frame["split"].astype(str) == split].copy()
    frame = frame.reset_index(drop=True)
    if frame.empty:
        raise RuntimeError(f"No rows found for dataset={dataset!r}, split={split!r}")

    frame["abs_path"] = frame["path"].map(lambda p: str((data_root / str(p)).resolve()))
    frame["basename"] = frame["abs_path"].map(lambda p: Path(p).name)
    frame = frame[frame["abs_path"].map(lambda p: Path(p).exists())].reset_index(drop=True)
    if frame.empty:
        raise RuntimeError("No source images exist on disk after resolving metadata paths.")

    if limit > 0 and limit < len(frame):
        frame = frame.sample(n=limit, random_state=seed).sort_values("abs_path").reset_index(drop=True)

    return frame


def _to_conf_list(result) -> list[float]:
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []
    conf = getattr(boxes, "conf", None)
    if conf is None:
        return []
    try:
        return [float(v) for v in conf.detach().cpu().tolist()]
    except Exception:
        try:
            return [float(v) for v in conf.tolist()]
        except Exception:
            return []


def _build_qa_grid(
    samples: list[dict[str, object]],
    output_path: Path,
    sample_size: int,
    seed: int,
) -> str:
    if not samples or sample_size <= 0:
        return ""

    rng = random.Random(seed)
    chosen = list(samples)
    rng.shuffle(chosen)
    chosen = chosen[: min(sample_size, len(chosen))]

    thumb_w = 320
    thumb_h = 320
    text_h = 28
    panel_gap = 10
    grid_gap = 16
    columns = 2
    panel_w = thumb_w * 2 + panel_gap * 3
    panel_h = thumb_h + text_h + panel_gap * 2
    rows = math.ceil(len(chosen) / columns)

    canvas = Image.new(
        "RGB",
        (
            columns * panel_w + (columns + 1) * grid_gap,
            rows * panel_h + (rows + 1) * grid_gap,
        ),
        color=(20, 20, 20),
    )
    font = ImageFont.load_default()

    for idx, sample in enumerate(chosen):
        row = idx // columns
        col = idx % columns
        x0 = grid_gap + col * (panel_w + grid_gap)
        y0 = grid_gap + row * (panel_h + grid_gap)

        original = Image.open(str(sample["original_path"])).convert("RGB")
        overlay = Image.open(str(sample["overlay_path"])).convert("RGB")
        original = ImageOps.fit(original, (thumb_w, thumb_h))
        overlay = ImageOps.fit(overlay, (thumb_w, thumb_h))

        canvas.paste(original, (x0 + panel_gap, y0 + panel_gap + text_h))
        canvas.paste(overlay, (x0 + panel_gap * 2 + thumb_w, y0 + panel_gap + text_h))

        draw = ImageDraw.Draw(canvas)
        conf_text = sample.get("max_conf")
        if conf_text is None:
            conf_label = "conf=n/a"
        else:
            conf_label = f"conf={float(conf_text):.3f}"
        text = f"{sample['basename']} | n={sample['n_instances']} | {conf_label}"
        draw.text((x0 + panel_gap, y0 + 6), text, fill=(235, 235, 235), font=font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, quality=95)
    return str(output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a trained YOLO26 salamander segmenter on AnimalCLEF SalamanderID2025 images."
    )
    parser.add_argument("--weights", type=str, default="")
    parser.add_argument("--data-root", type=str, default="~/scratch/animalclef2026")
    parser.add_argument("--dataset", type=str, default="SalamanderID2025")
    parser.add_argument("--split", type=str, default="test", choices=["train", "test", "all"])
    parser.add_argument("--project", type=str, default=str(DEFAULT_PROJECT))
    parser.add_argument("--name", type=str, default="")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.60)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--qa-sample-size", type=int, default=12)
    parser.add_argument("--exist-ok", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    try:
        from ultralytics import YOLO
    except Exception as exc:
        raise RuntimeError("Ultralytics is not available in the current environment.") from exc

    weights = _resolve_latest_weights(args.weights)
    if not weights.exists():
        raise FileNotFoundError(f"weights not found: {weights}")

    data_root = _resolve_path(args.data_root)
    project_dir = _resolve_path(args.project)
    project_dir.mkdir(parents=True, exist_ok=True)
    DEFAULT_MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

    manifest = _load_manifest(
        data_root=data_root,
        dataset=str(args.dataset),
        split=str(args.split),
        limit=int(args.limit),
        seed=int(args.seed),
    )

    weights_tag = weights.parent.parent.name if weights.parent.name == "weights" else weights.stem
    run_name = str(args.name).strip() or f"{weights_tag}-{args.dataset}-{args.split}"
    manifest_path = DEFAULT_MANIFEST_DIR / f"{run_name}_manifest.csv"
    source_list_path = DEFAULT_MANIFEST_DIR / f"{run_name}_sources.txt"

    manifest.to_csv(manifest_path, index=False)
    source_list_path.write_text("\n".join(manifest["abs_path"].tolist()) + "\n", encoding="utf-8")

    model = YOLO(str(weights))
    results = model.predict(
        source=str(source_list_path),
        task="segment",
        imgsz=int(args.imgsz),
        conf=float(args.conf),
        iou=float(args.iou),
        device=str(args.device),
        save=True,
        save_txt=True,
        save_conf=True,
        project=str(project_dir),
        name=run_name,
        exist_ok=bool(args.exist_ok),
        verbose=bool(args.verbose),
    )
    run_dir = _resolve_predict_save_dir(
        model=model,
        results=results,
        project_dir=project_dir,
        requested_name=run_name,
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    per_image_rows: list[dict[str, object]] = []
    qa_candidates: list[dict[str, object]] = []
    conf_values: list[float] = []
    images_with_masks = 0
    total_instances = 0

    for result in results:
        result_path = Path(str(getattr(result, "path", ""))).resolve()
        basename = result_path.name
        overlay_path = run_dir / basename
        conf_list = _to_conf_list(result)
        n_instances = len(conf_list)
        max_conf = max(conf_list) if conf_list else None
        conf_values.extend(conf_list)
        total_instances += n_instances
        if n_instances > 0:
            images_with_masks += 1

        row = {
            "original_path": str(result_path),
            "basename": basename,
            "overlay_path": str(overlay_path),
            "n_instances": n_instances,
            "max_conf": max_conf,
        }
        per_image_rows.append(row)
        if overlay_path.exists():
            qa_candidates.append(row)

    per_image_df = pd.DataFrame(per_image_rows)
    per_image_csv = run_dir / "per_image_predictions.csv"
    per_image_df.to_csv(per_image_csv, index=False)

    qa_grid_path = _build_qa_grid(
        samples=qa_candidates,
        output_path=run_dir / "qa_grid.jpg",
        sample_size=int(args.qa_sample_size),
        seed=int(args.seed),
    )

    valid_max_conf = per_image_df["max_conf"].dropna() if "max_conf" in per_image_df.columns else pd.Series(dtype=float)

    summary = {
        "weights": str(weights),
        "data_root": str(data_root),
        "dataset": str(args.dataset),
        "split": str(args.split),
        "manifest_csv": str(manifest_path),
        "source_list": str(source_list_path),
        "output_dir": str(run_dir),
        "images_scored": int(len(per_image_rows)),
        "images_with_masks": int(images_with_masks),
        "mask_coverage_rate": float(images_with_masks / len(per_image_rows)) if per_image_rows else 0.0,
        "total_instances": int(total_instances),
        "mean_instances_per_image": float(total_instances / len(per_image_rows)) if per_image_rows else 0.0,
        "mean_max_confidence": float(valid_max_conf.mean()) if not valid_max_conf.empty else None,
        "mean_instance_confidence": float(sum(conf_values) / len(conf_values)) if conf_values else None,
        "per_image_csv": str(per_image_csv),
        "qa_grid": qa_grid_path,
        "args": {
            "imgsz": int(args.imgsz),
            "conf": float(args.conf),
            "iou": float(args.iou),
            "device": str(args.device),
            "limit": int(args.limit),
            "seed": int(args.seed),
            "qa_sample_size": int(args.qa_sample_size),
        },
    }

    summary_path = run_dir / "prediction_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
