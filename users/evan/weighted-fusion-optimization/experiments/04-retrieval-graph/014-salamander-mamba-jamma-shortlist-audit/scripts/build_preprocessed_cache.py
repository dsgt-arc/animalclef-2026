#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import re
import shutil
import sys
import time

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from preprocessed_cache_utils import (  # noqa: E402
    acquire_cache_lock,
    cache_done_path,
    cache_is_ready,
    cache_manifest_path,
    cache_summary_path,
    load_preprocessed_cache_summary,
    write_json,
)
from run_matcher_shortlist_audit import _build_preprocessed_images, _load_pipeline_and_extras  # noqa: E402
from _shortlist_audit_utils import select_eval_frame  # noqa: E402
from animalclef_pipeline.data import list_dataset_bundles, load_competition_metadata  # noqa: E402
from animalclef_pipeline.preprocess import resolve_preprocess_mode  # noqa: E402
from animalclef_pipeline.utils import set_seed  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build an experiment-local cache of preprocessed images.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument(
        "--protocol",
        type=str,
        default="full_labeled_train",
        choices=["full_labeled_train", "pipeline_val"],
    )
    parser.add_argument("--limit-items", type=int, default=None)
    parser.add_argument(
        "--seg-device-override",
        type=str,
        default=None,
        help="Optional preprocessing segmentation-device override, e.g. cpu or cuda.",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def _safe_file_stem(value: object, *, fallback: str) -> str:
    text = str(value).strip()
    if not text:
        return fallback
    text = re.sub(r"[^A-Za-z0-9._-]+", "-", text)
    text = text.strip("-.")
    return text or fallback


def main() -> None:
    args = parse_args()
    cache_dir = Path(args.output_dir).expanduser()
    cfg, extras = _load_pipeline_and_extras(args.config)
    cfg.validate()
    set_seed(cfg.experiment.seed)
    if args.limit_items is not None:
        extras.audit.limit_items = int(args.limit_items)
    if args.seg_device_override:
        cfg.preprocessing.seg_device = str(args.seg_device_override)

    if cache_is_ready(cache_dir) and not args.force:
        summary = load_preprocessed_cache_summary(cache_dir)
        print(
            f"Preprocessed cache already ready at {cache_dir} "
            f"(dataset={summary.get('dataset_name')}, n_items={summary.get('n_items')})."
        )
        return

    with acquire_cache_lock(cache_dir):
        if cache_is_ready(cache_dir) and not args.force:
            summary = load_preprocessed_cache_summary(cache_dir)
            print(
                f"Preprocessed cache became ready while waiting for lock at {cache_dir} "
                f"(dataset={summary.get('dataset_name')}, n_items={summary.get('n_items')})."
            )
            return

        work_dir = cache_dir / "_tmp_build"
        if work_dir.exists():
            shutil.rmtree(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        images_dir = work_dir / "images"
        images_dir.mkdir(parents=True, exist_ok=True)

        dataset_obj, meta, _ = load_competition_metadata(cfg.data.root_dir)
        bundles = list_dataset_bundles(meta, include=cfg.data.datasets)
        if len(bundles) != 1:
            raise RuntimeError(f"Expected exactly one dataset for preprocessing cache build, got {len(bundles)}.")
        bundle = bundles[0]
        dataset_name = str(bundle.name)
        eval_df, split_info = select_eval_frame(cfg, bundle, args.protocol)
        if eval_df.empty:
            raise RuntimeError(f"No evaluation rows found for {dataset_name} with protocol={args.protocol}.")

        build_t0 = time.perf_counter()
        eval_df_for_cache, images = _build_preprocessed_images(
            cfg=cfg,
            dataset_name=dataset_name,
            eval_df=eval_df,
            root=dataset_obj.root,
            limit_items=extras.audit.limit_items,
            use_global_tta=False,
        )
        build_seconds = time.perf_counter() - build_t0

        rows: list[dict[str, object]] = []
        for idx, (_, row) in enumerate(eval_df_for_cache.iterrows()):
            image = images[idx]
            image_id = row.get("image_id", idx)
            filename = f"{idx:06d}-{_safe_file_stem(image_id, fallback='image')}.png"
            temp_image_path = images_dir / filename
            final_image_path = (cache_dir / "images" / filename).resolve()
            image.save(temp_image_path, format="PNG")
            row_dict = row.to_dict()
            row_dict["original_path"] = str(row_dict.get("path", ""))
            row_dict["path"] = str(final_image_path)
            row_dict["cache_index"] = int(idx)
            rows.append(row_dict)

        manifest_df = eval_df_for_cache.iloc[0:0].copy()
        if rows:
            manifest_df = pd.DataFrame.from_records(rows)
        manifest_path = work_dir / cache_manifest_path(".").name
        manifest_df.to_csv(manifest_path, index=False)

        summary = {
            "config_path": str(Path(args.config).expanduser()),
            "cache_dir": str(cache_dir),
            "dataset_name": dataset_name,
            "protocol": str(args.protocol),
            "limit_items": extras.audit.limit_items,
            "n_items": int(len(manifest_df)),
            "preprocess_mode": resolve_preprocess_mode(cfg.preprocessing, dataset_name),
            "seg_device": str(cfg.preprocessing.seg_device),
            "split_info": dict(split_info),
            "build_seconds": float(build_seconds),
        }
        write_json(work_dir / cache_summary_path(".").name, summary)

        final_images_dir = cache_dir / "images"
        if final_images_dir.exists():
            shutil.rmtree(final_images_dir)
        shutil.move(str(images_dir), str(final_images_dir))
        shutil.move(str(manifest_path), str(cache_manifest_path(cache_dir)))
        shutil.move(str(work_dir / cache_summary_path(".").name), str(cache_summary_path(cache_dir)))
        cache_done_path(cache_dir).write_text("ok\n", encoding="utf-8")
        shutil.rmtree(work_dir, ignore_errors=True)
        print(
            f"Built preprocessed cache at {cache_dir} "
            f"(dataset={dataset_name}, n_items={len(manifest_df)}, build_seconds={build_seconds:.2f})."
        )


if __name__ == "__main__":
    main()
