"""Optional image preprocessing stage.

This module inserts a cacheable image-materialization stage ahead of global
feature extraction and local matching. Preprocessing is configured per species
via ordered YAML steps, e.g.::

    preprocess_steps:
      - op: upscale
        min_shorter_side: 128
        resample: lanczos

The initial registry only includes a conservative resize-based upscaler, but
future model-backed operations (DRCT, denoisers, JPEG cleanup) can plug into
``apply_preprocess_step`` without changing the DAG shape.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import luigi
import pandas as pd
from PIL import Image

from ..data import get_species_meta, load_dataset
from ..timing import timed_event
from .base import BaseTask, atomic_write_path


RESAMPLE_MAP = {
    "nearest": Image.Resampling.NEAREST,
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
}


def get_preprocess_steps(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Return ordered preprocessing steps from species config.

    Missing / empty config means preprocessing is disabled.
    """
    steps = cfg.get("preprocess_steps", []) or []
    if not isinstance(steps, list):
        raise TypeError("preprocess_steps must be a list of step dicts")
    normalized: List[Dict[str, Any]] = []
    for idx, step in enumerate(steps):
        if not isinstance(step, dict):
            raise TypeError(f"preprocess_steps[{idx}] must be a dict")
        if "op" not in step:
            raise ValueError(f"preprocess_steps[{idx}] is missing required key 'op'")
        normalized.append(dict(step))
    return normalized


def preprocessing_enabled(cfg: Dict[str, Any]) -> bool:
    return len(get_preprocess_steps(cfg)) > 0


def step_signature(steps: Iterable[Dict[str, Any]]) -> str:
    return json.dumps(list(steps), sort_keys=True, separators=(",", ":"))


def _upscale_to_min_shorter_side(
    img: Image.Image, step: Dict[str, Any]
) -> Tuple[Image.Image, bool]:
    target = int(step.get("min_shorter_side", 0) or 0)
    if target <= 0:
        raise ValueError("upscale step requires min_shorter_side > 0")

    w, h = img.size
    shorter = min(w, h)
    if shorter >= target:
        return img, False

    resample_name = str(step.get("resample", "lanczos")).lower()
    if resample_name not in RESAMPLE_MAP:
        raise ValueError(
            f"Unsupported upscale resample '{resample_name}'. "
            f"Choose from {sorted(RESAMPLE_MAP)}"
        )

    scale = float(target) / float(shorter)
    new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return img.resize(new_size, RESAMPLE_MAP[resample_name]), True


def _download_drct_weights(weights_dir: Path) -> Path:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover - exercised on GPU smoke job
        raise RuntimeError(
            "DRCT preprocessing requires huggingface_hub; install pipeline with "
            "`uv sync --extra gpu`."
        ) from exc

    weights_dir.mkdir(parents=True, exist_ok=True)
    candidate = weights_dir / "DRCT-L_X4.pth"
    if candidate.exists():
        return candidate
    downloaded = hf_hub_download(
        repo_id="ndkhanh95/DRCT",
        filename="DRCT-L_X4.pth",
        local_dir=str(weights_dir),
    )
    return Path(downloaded)


@lru_cache(maxsize=4)
def _load_drct_model_cached(weights_path: str, device: str):
    try:
        from spandrel import ImageModelDescriptor, ModelLoader
    except ImportError as exc:  # pragma: no cover - exercised on GPU smoke job
        raise RuntimeError(
            "DRCT preprocessing requires spandrel; install pipeline with "
            "`uv sync --extra gpu`."
        ) from exc

    import torch

    model = ModelLoader().load_from_file(str(weights_path))
    if not isinstance(model, ImageModelDescriptor):
        raise TypeError(f"Unexpected SR model type loaded from {weights_path}")
    return model.to(torch.device(device)).eval()


def _drct_sr_image(
    model, img: Image.Image, device: str, max_input_dim: int
) -> Image.Image:
    import torch
    import torchvision.transforms.functional as TF

    w, h = img.size
    if max(h, w) > max_input_dim:
        ratio = max_input_dim / max(h, w)
        img = img.resize(
            (max(1, int(w * ratio)), max(1, int(h * ratio))), Image.LANCZOS
        )

    tensor = TF.to_tensor(img).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(tensor)
    output = output.squeeze(0).clamp(0, 1).cpu()
    return TF.to_pil_image(output)


def _drct_upscale(
    img: Image.Image,
    step: Dict[str, Any],
    runtime: Dict[str, Any],
) -> Tuple[Image.Image, bool]:
    trigger = int(step.get("min_shorter_side", 0) or 0)
    if trigger <= 0:
        raise ValueError("drct_upscale step requires min_shorter_side > 0")

    w, h = img.size
    shorter = min(w, h)
    if shorter >= trigger:
        return img, False

    device = str(runtime.get("device", "cuda"))
    weights_dir = Path(runtime["weights_dir"])
    weights_path = _download_drct_weights(weights_dir)
    model = _load_drct_model_cached(str(weights_path), device)
    max_input_dim = int(step.get("max_input_dim", runtime.get("max_input_dim", 1024)))
    sr_img = _drct_sr_image(model, img, device=device, max_input_dim=max_input_dim)

    target = int(step.get("target_shorter_side", 0) or 0)
    if target > 0:
        sw, sh = sr_img.size
        sr_shorter = min(sw, sh)
        if sr_shorter != target:
            scale = float(target) / float(sr_shorter)
            sr_img = sr_img.resize(
                (max(1, round(sw * scale)), max(1, round(sh * scale))),
                Image.Resampling.LANCZOS,
            )

    return sr_img, True


def apply_preprocess_step(
    img: Image.Image,
    step: Dict[str, Any],
    runtime: Dict[str, Any] | None = None,
) -> Tuple[Image.Image, bool]:
    """Apply one preprocessing step and return ``(image, changed)``."""
    op = str(step.get("op", "")).strip().lower()
    runtime = runtime or {}
    if op == "upscale":
        return _upscale_to_min_shorter_side(img, step)
    if op == "drct_upscale":
        return _drct_upscale(img, step, runtime)
    raise ValueError(f"Unsupported preprocessing op: {op}")


def apply_preprocess_steps(
    img: Image.Image,
    steps: Iterable[Dict[str, Any]],
    runtime: Dict[str, Any] | None = None,
) -> Tuple[Image.Image, bool]:
    current = img
    changed_any = False
    runtime = runtime or {}
    for step in steps:
        current, changed = apply_preprocess_step(current, step, runtime=runtime)
        changed_any = changed_any or changed
    return current, changed_any


class PreprocessSplitImages(BaseTask):
    """Materialize preprocessed images + manifest for one species / split."""

    split = luigi.Parameter(default="test")

    def output(self):
        return self.output_path("preprocess", str(self.split), "manifest.parquet")

    def image_output_dir(self) -> Path:
        return Path(self.output().path).parent / "images"

    def summary_output_path(self) -> Path:
        return Path(self.output().path).parent / "summary.json"

    def run(self):
        cfg = self.species_cfg()
        steps = get_preprocess_steps(cfg)
        if not steps:
            raise RuntimeError(
                "PreprocessSplitImages requires non-empty preprocess_steps"
            )

        dataset = load_dataset(str(self.data_root))
        sp_meta = get_species_meta(
            dataset.metadata, str(self.species), str(self.split), limit=int(self.limit)
        )

        import torch

        runtime = {
            "device": str(
                cfg.get(
                    "preprocess_device",
                    "cuda" if torch.cuda.is_available() else "cpu",
                )
            ),
            "weights_dir": str(
                Path(str(self.artifact_root)) / "_shared" / "preprocess-weights"
            ),
            "max_input_dim": int(cfg.get("preprocess_max_input_dim", 1024)),
        }

        image_root = self.image_output_dir()
        image_root.mkdir(parents=True, exist_ok=True)
        sig = step_signature(steps)
        rows: List[Dict[str, Any]] = []
        modified_count = 0

        with timed_event(
            "preprocess_split_images",
            species=str(self.species),
            split=str(self.split),
            n_rows=int(len(sp_meta)),
            n_steps=int(len(steps)),
            step_signature=sig,
        ):
            for row in sp_meta.itertuples(index=False):
                src_rel = str(row.path)
                src_abs = os.path.join(str(self.data_root), src_rel)
                with Image.open(src_abs) as img_in:
                    src_img = img_in.convert("RGB")
                    src_w, src_h = src_img.size
                    out_img, modified = apply_preprocess_steps(
                        src_img, steps, runtime=runtime
                    )
                    out_w, out_h = out_img.size

                if modified:
                    modified_count += 1
                    rel_stem = Path(src_rel)
                    out_abs = image_root / rel_stem.parent / f"{rel_stem.stem}.png"
                    out_abs.parent.mkdir(parents=True, exist_ok=True)
                    with atomic_write_path(str(out_abs)) as tmp_path:
                        out_img.save(tmp_path, format="PNG")
                    processed_path = str(out_abs)
                else:
                    processed_path = src_abs

                rows.append(
                    {
                        "image_id": str(row.image_id),
                        "path": src_rel,
                        "processed_path": processed_path,
                        "split": str(self.split),
                        "modified": bool(modified),
                        "src_width": int(src_w),
                        "src_height": int(src_h),
                        "processed_width": int(out_w),
                        "processed_height": int(out_h),
                        "step_signature": sig,
                    }
                )

        manifest = pd.DataFrame(rows)
        with atomic_write_path(self.output().path) as tmp_path:
            manifest.to_parquet(tmp_path, index=False)

        summary = {
            "species": str(self.species),
            "split": str(self.split),
            "n_rows": int(len(manifest)),
            "n_modified": int(modified_count),
            "modified_fraction": float(modified_count / max(1, len(manifest))),
            "steps": steps,
            "step_signature": sig,
        }
        with atomic_write_path(str(self.summary_output_path())) as tmp_path:
            with open(tmp_path, "w") as f:
                json.dump(summary, f, indent=2, sort_keys=True)

        print(
            f"[preprocess] species={self.species} split={self.split} "
            f"modified={modified_count}/{len(manifest)} "
            f"summary={self.summary_output_path()}"
        )
