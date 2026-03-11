#!/usr/bin/env python3
from __future__ import annotations

"""
Light wrapper for Ultralytics segmentation training.

Example:
PYTHONPATH=src python scripts/segmentation/run_yolo_train.py \
  --data experiments/salamander-seg/003-yolo-seg-train/artifacts/yolo_dataset/salamander_seg.yaml \
  --model yolo26s-seg.pt \
  --project experiments/salamander-seg/003-yolo-seg-train/artifacts/runs \
  --name yolo26s-seg \
  --imgsz 640 --epochs 100 --batch 16 --device 0
"""

import argparse
import json
from pathlib import Path


def _resolve_path(path_value: str) -> Path:
    p = Path(path_value).expanduser()
    if p.is_absolute():
        return p.resolve()
    return (Path.cwd() / p).resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Ultralytics YOLO segmentation model.")
    parser.add_argument("--data", type=str, required=True, help="YOLO dataset YAML path.")
    parser.add_argument("--model", type=str, required=True, help="Model checkpoint name/path.")
    parser.add_argument("--project", type=str, required=True, help="Ultralytics project output dir.")
    parser.add_argument("--name", type=str, required=True, help="Ultralytics run name.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--run-val", action="store_true", help="Run validation after training.")
    parser.add_argument("--predict-source", type=str, default=None, help="Optional source path for post-train predict.")
    parser.add_argument("--conf", type=float, default=0.25, help="Predict confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.7, help="Predict IoU threshold.")
    parser.add_argument("--exist-ok", action="store_true", help="Allow overwriting run name.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    try:
        from ultralytics import YOLO
    except Exception as exc:
        raise RuntimeError(
            "Ultralytics is not available. Install optional dependency, e.g. `uv sync --extra yolo`."
        ) from exc

    data_path = _resolve_path(args.data)
    project_dir = _resolve_path(args.project)
    project_dir.mkdir(parents=True, exist_ok=True)

    if not data_path.exists():
        raise FileNotFoundError(f"data yaml not found: {data_path}")

    run_cfg = {
        "data": str(data_path),
        "model": str(args.model),
        "project": str(project_dir),
        "name_requested": str(args.name),
        "imgsz": int(args.imgsz),
        "epochs": int(args.epochs),
        "batch": int(args.batch),
        "workers": int(args.workers),
        "device": str(args.device),
        "seed": int(args.seed),
        "patience": int(args.patience),
        "exist_ok": bool(args.exist_ok),
    }

    model = YOLO(str(args.model))
    train_results = model.train(
        task="segment",
        data=str(data_path),
        project=str(project_dir),
        name=str(args.name),
        imgsz=int(args.imgsz),
        epochs=int(args.epochs),
        batch=int(args.batch),
        workers=int(args.workers),
        device=str(args.device),
        seed=int(args.seed),
        patience=int(args.patience),
        exist_ok=bool(args.exist_ok),
    )

    save_dir: Path | None = None
    trainer = getattr(model, "trainer", None)
    if trainer is not None:
        trainer_save_dir = getattr(trainer, "save_dir", None)
        if trainer_save_dir:
            save_dir = Path(trainer_save_dir).expanduser().resolve()
    if save_dir is None and train_results is not None:
        results_save_dir = getattr(train_results, "save_dir", None)
        if results_save_dir:
            save_dir = Path(results_save_dir).expanduser().resolve()
    if save_dir is None:
        save_dir = (project_dir / args.name).resolve()

    run_cfg["save_dir"] = str(save_dir)

    if args.run_val:
        model.val(
            task="segment",
            data=str(data_path),
            imgsz=int(args.imgsz),
            batch=int(args.batch),
            workers=int(args.workers),
            device=str(args.device),
        )

    if args.predict_source:
        if "://" in args.predict_source:
            predict_source = args.predict_source
        else:
            predict_source = str(_resolve_path(args.predict_source))
        model.predict(
            source=predict_source,
            imgsz=int(args.imgsz),
            conf=float(args.conf),
            iou=float(args.iou),
            save=True,
            save_txt=True,
            save_conf=True,
            project=str(project_dir),
            name=f"{args.name}-predict",
            device=str(args.device),
            exist_ok=True,
        )

    cfg_path = save_dir / "run_config.json"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(run_cfg, indent=2), encoding="utf-8")

    print(json.dumps(run_cfg, indent=2))


if __name__ == "__main__":
    main()
