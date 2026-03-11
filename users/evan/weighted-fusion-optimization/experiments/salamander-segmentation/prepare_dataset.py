#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import yaml


EXPERIMENT_DIR = Path(__file__).resolve().parent
DEFAULT_ZIP = (EXPERIMENT_DIR / "My First Project.v1i.yolo26.zip").resolve()
DEFAULT_EXTRACT_DIR = (EXPERIMENT_DIR / "data" / "roboflow_export").resolve()
DEFAULT_OUTPUT_DIR = (EXPERIMENT_DIR / "data" / "yolo26_single_class").resolve()
DEFAULT_SUMMARY_JSON = (EXPERIMENT_DIR / "artifacts" / "dataset_summary.json").resolve()


def _resolve_path(path_value: str) -> Path:
    path = Path(path_value).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (Path.cwd() / path).resolve()


def _remove_tree(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
        return
    if path.exists():
        shutil.rmtree(path)


def _ensure_empty_dir(path: Path, overwrite: bool) -> None:
    if path.exists() and overwrite:
        _remove_tree(path)
    path.mkdir(parents=True, exist_ok=True)


def _extract_zip(zip_path: Path, extract_dir: Path, overwrite: bool) -> None:
    extracted_marker = extract_dir / ".extract_complete.json"
    if extract_dir.exists() and extracted_marker.exists() and not overwrite:
        return

    _ensure_empty_dir(extract_dir, overwrite=overwrite)
    with ZipFile(zip_path) as zf:
        zf.extractall(extract_dir)

    extracted_marker.write_text(
        json.dumps(
            {
                "source_zip": str(zip_path),
                "extract_dir": str(extract_dir),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _copy_or_link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        try:
            if src.samefile(dst):
                return
        except OSError:
            pass
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _normalize_label_file(src: Path, dst: Path, class_counter: Counter[str]) -> int:
    line_count = 0
    out_lines: list[str] = []
    for raw_line in src.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        class_counter[parts[0]] += 1
        if len(parts) >= 2:
            out_lines.append("0 " + " ".join(parts[1:]))
            line_count += 1

    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")
    return line_count


def _prepare_split(
    raw_root: Path,
    output_root: Path,
    raw_split: str,
    out_split: str,
    original_class_counts: Counter[str],
) -> dict[str, int]:
    src_images = raw_root / raw_split / "images"
    src_labels = raw_root / raw_split / "labels"
    dst_images = output_root / out_split / "images"
    dst_labels = output_root / out_split / "labels"

    image_files = sorted(p for p in src_images.iterdir() if p.is_file())
    label_files = sorted(p for p in src_labels.iterdir() if p.is_file())

    if not image_files:
        return {"images": 0, "label_files": 0, "objects": 0}

    dst_images.mkdir(parents=True, exist_ok=True)
    dst_labels.mkdir(parents=True, exist_ok=True)

    for image_path in image_files:
        _copy_or_link(image_path, dst_images / image_path.name)

    object_count = 0
    for label_path in label_files:
        object_count += _normalize_label_file(
            src=label_path,
            dst=dst_labels / label_path.name,
            class_counter=original_class_counts,
        )

    return {
        "images": len(image_files),
        "label_files": len(label_files),
        "objects": object_count,
    }


def _write_dataset_yaml(output_root: Path, has_test: bool) -> Path:
    dataset_yaml = {
        "path": str(output_root),
        "train": "train/images",
        "val": "val/images",
        "nc": 1,
        "names": ["salamander"],
    }
    if has_test:
        dataset_yaml["test"] = "test/images"

    yaml_path = output_root / "dataset.yaml"
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text(yaml.safe_dump(dataset_yaml, sort_keys=False), encoding="utf-8")
    return yaml_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract and normalize the local Roboflow YOLO26 salamander segmentation export."
    )
    parser.add_argument("--zip-path", type=str, default=str(DEFAULT_ZIP))
    parser.add_argument("--extract-dir", type=str, default=str(DEFAULT_EXTRACT_DIR))
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--summary-json", type=str, default=str(DEFAULT_SUMMARY_JSON))
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    zip_path = _resolve_path(args.zip_path)
    extract_dir = _resolve_path(args.extract_dir)
    output_dir = _resolve_path(args.output_dir)
    summary_json = _resolve_path(args.summary_json)

    if not zip_path.exists():
        raise FileNotFoundError(f"zip export not found: {zip_path}")

    _extract_zip(zip_path=zip_path, extract_dir=extract_dir, overwrite=bool(args.overwrite))
    _ensure_empty_dir(output_dir, overwrite=bool(args.overwrite))

    original_class_counts: Counter[str] = Counter()
    split_summary = {
        "train": _prepare_split(
            raw_root=extract_dir,
            output_root=output_dir,
            raw_split="train",
            out_split="train",
            original_class_counts=original_class_counts,
        ),
        "val": _prepare_split(
            raw_root=extract_dir,
            output_root=output_dir,
            raw_split="valid",
            out_split="val",
            original_class_counts=original_class_counts,
        ),
    }

    has_test = (extract_dir / "test" / "images").exists() and any(
        (extract_dir / "test" / "images").iterdir()
    )
    if has_test:
        split_summary["test"] = _prepare_split(
            raw_root=extract_dir,
            output_root=output_dir,
            raw_split="test",
            out_split="test",
            original_class_counts=original_class_counts,
        )

    dataset_yaml_path = _write_dataset_yaml(output_root=output_dir, has_test=has_test)

    summary = {
        "source_zip": str(zip_path),
        "raw_extract_dir": str(extract_dir),
        "normalized_output_dir": str(output_dir),
        "dataset_yaml": str(dataset_yaml_path),
        "split_summary": split_summary,
        "original_class_counts": dict(sorted(original_class_counts.items())),
        "normalized_class_map": {"0": "salamander"},
    }
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
