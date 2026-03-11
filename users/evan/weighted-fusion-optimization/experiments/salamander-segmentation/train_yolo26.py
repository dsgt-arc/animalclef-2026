#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


EXPERIMENT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = (EXPERIMENT_DIR / "data" / "yolo26_single_class" / "dataset.yaml").resolve()
DEFAULT_PROJECT = (EXPERIMENT_DIR / "artifacts" / "runs").resolve()
DEFAULT_LATEST_RUN_JSON = (EXPERIMENT_DIR / "artifacts" / "latest_train_run.json").resolve()


def _default_model_path() -> Path:
    candidates = [
        (EXPERIMENT_DIR / "weights" / "yolo26s-seg.pt").resolve(),
        (EXPERIMENT_DIR.parent.parent / "yolo26s-seg.pt").resolve(),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _resolve_path(path_value: str) -> Path:
    path = Path(path_value).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (Path.cwd() / path).resolve()


def _to_serializable(value):
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): _to_serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_serializable(v) for v in value]
    try:
        return float(value)
    except Exception:
        return str(value)


def _extract_metrics(obj) -> dict[str, object]:
    if obj is None:
        return {}

    metrics: dict[str, object] = {}

    results_dict = getattr(obj, "results_dict", None)
    if isinstance(results_dict, dict):
        metrics.update({str(k): _to_serializable(v) for k, v in results_dict.items()})

    for attr_name in ("fitness", "speed"):
        attr_value = getattr(obj, attr_name, None)
        if attr_value is None:
            continue
        metrics[attr_name] = _to_serializable(attr_value)

    return metrics


def _resolve_save_dir(model, train_results, project_dir: Path, run_name: str) -> Path:
    trainer = getattr(model, "trainer", None)
    if trainer is not None:
        trainer_save_dir = getattr(trainer, "save_dir", None)
        if trainer_save_dir:
            return Path(trainer_save_dir).expanduser().resolve()

    if train_results is not None:
        results_save_dir = getattr(train_results, "save_dir", None)
        if results_save_dir:
            return Path(results_save_dir).expanduser().resolve()

    return (project_dir / run_name).resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a YOLO26 salamander segmentation model.")
    parser.add_argument("--data", type=str, default=str(DEFAULT_DATA))
    parser.add_argument("--model", type=str, default=str(_default_model_path()))
    parser.add_argument("--project", type=str, default=str(DEFAULT_PROJECT))
    parser.add_argument("--name", type=str, default="yolo26s-seg-salamander")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--exist-ok", action="store_true")
    parser.add_argument("--skip-val", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    try:
        from ultralytics import YOLO
    except Exception as exc:
        raise RuntimeError("Ultralytics is not available in the current environment.") from exc

    data_path = _resolve_path(args.data)
    model_path = _resolve_path(args.model)
    project_dir = _resolve_path(args.project)

    if not data_path.exists():
        raise FileNotFoundError(
            f"dataset yaml not found: {data_path}. Run prepare_dataset.py first."
        )
    if not model_path.exists():
        raise FileNotFoundError(f"model checkpoint not found: {model_path}")

    project_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(model_path))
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

    save_dir = _resolve_save_dir(
        model=model,
        train_results=train_results,
        project_dir=project_dir,
        run_name=str(args.name),
    )
    best_checkpoint = save_dir / "weights" / "best.pt"
    last_checkpoint = save_dir / "weights" / "last.pt"

    val_metrics: dict[str, object] = {}
    if not args.skip_val:
        val_model = YOLO(str(best_checkpoint if best_checkpoint.exists() else model_path))
        val_results = val_model.val(
            task="segment",
            data=str(data_path),
            split="val",
            imgsz=int(args.imgsz),
            batch=int(args.batch),
            workers=int(args.workers),
            device=str(args.device),
            plots=True,
        )
        val_metrics = _extract_metrics(val_results)

    summary = {
        "data": str(data_path),
        "model_init": str(model_path),
        "project": str(project_dir),
        "run_name": str(args.name),
        "save_dir": str(save_dir),
        "best_checkpoint": str(best_checkpoint) if best_checkpoint.exists() else "",
        "last_checkpoint": str(last_checkpoint) if last_checkpoint.exists() else "",
        "results_csv": str(save_dir / "results.csv"),
        "train_metrics": _extract_metrics(train_results),
        "val_metrics": val_metrics,
        "args": {
            "imgsz": int(args.imgsz),
            "epochs": int(args.epochs),
            "batch": int(args.batch),
            "workers": int(args.workers),
            "device": str(args.device),
            "seed": int(args.seed),
            "patience": int(args.patience),
            "exist_ok": bool(args.exist_ok),
            "skip_val": bool(args.skip_val),
        },
    }

    summary_path = save_dir / "train_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    DEFAULT_LATEST_RUN_JSON.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_LATEST_RUN_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

