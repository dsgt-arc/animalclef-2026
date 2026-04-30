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


# Side-effect ops are not part of the linear ``apply_preprocess_steps`` chain.
# They consume the source image but produce auxiliary outputs (extra manifest
# columns, files written next to ``processed_path``) instead of replacing the
# main pipeline image. Add to this set as new side-effect ops are introduced.
SIDE_EFFECT_OPS = frozenset({"fauna_canonical_uv"})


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
    if op in SIDE_EFFECT_OPS:
        # Side-effect ops are run separately by the caller; they are not part
        # of the in-chain image transform.
        return img, False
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
        if str(step.get("op", "")).strip().lower() in SIDE_EFFECT_OPS:
            continue
        current, changed = apply_preprocess_step(current, step, runtime=runtime)
        changed_any = changed_any or changed
    return current, changed_any


def split_chain_and_side_steps(
    steps: Iterable[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Partition steps into ``(chain_steps, side_steps)``."""
    chain: List[Dict[str, Any]] = []
    side: List[Dict[str, Any]] = []
    for step in steps:
        op = str(step.get("op", "")).strip().lower()
        if op in SIDE_EFFECT_OPS:
            side.append(step)
        else:
            chain.append(step)
    return chain, side


def has_canonical_uv_step(cfg: Dict[str, Any]) -> bool:
    """True if the species config requests Fauna canonical-UV preprocessing."""
    return any(
        str(step.get("op", "")).strip().lower() == "fauna_canonical_uv"
        for step in get_preprocess_steps(cfg)
    )


def has_chain_preprocess_steps(cfg: Dict[str, Any]) -> bool:
    """True if any non-side-effect preprocessing op is configured.

    Side-effect ops (e.g. ``fauna_canonical_uv``) only emit auxiliary
    artefacts and leave ``processed_path`` pointing at the source image, so
    consumers that only need the natural image (global feature extraction)
    don't need to depend on PreprocessSplitImages just because canonical-UV
    is on.
    """
    return any(
        str(step.get("op", "")).strip().lower() not in SIDE_EFFECT_OPS
        for step in get_preprocess_steps(cfg)
    )


def get_canonical_uv_step(cfg: Dict[str, Any]) -> Dict[str, Any] | None:
    for step in get_preprocess_steps(cfg):
        if str(step.get("op", "")).strip().lower() == "fauna_canonical_uv":
            return step
    return None


class BuildSpeciesCanonical(BaseTask):
    """Build a single consensus canonical mesh shared by every image of a species.

    Aggregates Fauna shape embeddings across one image per training identity,
    averages them, and runs DMTet once on the mean embedding to produce a stable
    canonical mesh + UV chart. Per-image canonical UV preprocessing then uses
    ``infer_with_canonical`` so every UV PNG ends up in the same coordinate
    system — required for cross-image keypoint matching.

    Output: ``{artifact_root}/{species}/preprocess/canonical_mesh.pt``.
    """

    # Loads Fauna onto GPU and runs DMTet — must serialise with other GPU
    # tasks under Luigi's resource accounting.
    resources = {"gpu": 1}

    def output(self):
        return self.output_path("preprocess", "canonical_mesh.pt")

    def summary_output_path(self) -> Path:
        return Path(self.output().path).parent / "canonical_mesh.summary.json"

    def run(self):
        cfg = self.species_cfg()
        if not has_canonical_uv_step(cfg):
            raise RuntimeError(
                "BuildSpeciesCanonical was scheduled but the species config has no "
                "fauna_canonical_uv preprocessing step."
            )
        # Pre-flight: surface bad canonical_uv config before loading Fauna
        # and running DMTet (which is the most expensive step in this task).
        from ..preprocessing.canonical_uv.runtime import validate_canonical_uv_step

        validate_canonical_uv_step(get_canonical_uv_step(cfg))
        if not self.has_train:
            raise RuntimeError(
                f"BuildSpeciesCanonical needs a labelled train split; species "
                f"{self.species} has none. Use a discovery-only canonical build "
                f"(future work)."
            )

        from ..preprocessing.canonical_uv.fauna import (
            FaunaInference,
            save_consensus_mesh,
        )

        import torch

        canonical_step = get_canonical_uv_step(cfg) or {}
        # Default: average a 256-image random sample of the labelled train
        # split. Stratification is opt-in via ``consensus_images_per_identity``
        # for cases where photo counts are wildly imbalanced and you want
        # each identity to contribute equally to the mean. Pass 0 explicitly
        # to use every labelled train image (slow on large species).
        n_per_id = int(canonical_step.get("consensus_images_per_identity", 0))
        max_identities = int(canonical_step.get("consensus_max_identities", 0))
        max_total = int(canonical_step.get("consensus_max_total_images", 256))
        seed = int(canonical_step.get("consensus_seed", 42))

        dataset = load_dataset(str(self.data_root))
        train_meta = get_species_meta(
            dataset.metadata, str(self.species), "train", limit=int(self.limit)
        )
        if "identity" not in train_meta.columns or train_meta.empty:
            raise RuntimeError(
                f"No labelled train rows for {self.species}; cannot build consensus."
            )

        sampled = train_meta.dropna(subset=["identity"]).copy()

        if n_per_id > 0:
            shuffled = sampled.sample(frac=1.0, random_state=seed).reset_index(
                drop=True
            )
            sampled = shuffled.groupby("identity").head(n_per_id)

        if max_identities > 0:
            keep = sampled["identity"].unique()[:max_identities]
            sampled = sampled[sampled["identity"].isin(keep)]

        if max_total > 0 and len(sampled) > max_total:
            sampled = sampled.sample(n=max_total, random_state=seed)

        if sampled.empty:
            raise RuntimeError(
                f"BuildSpeciesCanonical produced an empty sample for {self.species}."
            )

        device = "cuda" if torch.cuda.is_available() else "cpu"
        fauna = FaunaInference(
            checkpoint_path=cfg.get("fauna_checkpoint_path"),
            device=device,
            fauna_root=cfg.get("fauna_root"),
        )
        # Trigger model load (also fixes self.device).
        _ = fauna.model

        embeddings: List[Any] = []
        image_ids: List[str] = []
        with timed_event(
            "build_species_canonical_encode",
            species=str(self.species),
            n_images=int(len(sampled)),
        ):
            for row in sampled.itertuples(index=False):
                src_abs = os.path.join(str(self.data_root), str(row.path))
                with Image.open(src_abs) as img_in:
                    pil = img_in.convert("RGB")
                tensor = fauna.preprocess_image(pil)
                emb = fauna.encode_shape_embedding(tensor)[0]
                embeddings.append(emb.detach().cpu())
                image_ids.append(str(row.image_id))

        stacked = torch.stack(embeddings, dim=0)
        consensus = stacked.mean(dim=0).to(fauna.device)
        with timed_event("build_species_canonical_dmtet", species=str(self.species)):
            # Fauna DMTet expects a single 1-D shape embedding; get_sdf() adds
            # the point dimension internally. Passing [1, D] makes its repeat()
            # call fail at runtime.
            prior = fauna.build_canonical(consensus)

        # Validate the canonical mesh exposes a UV chart NOW, while we have
        # diagnostic info on hand. Otherwise the failure surfaces later as
        # "Fauna prior_shape lacks UV coordinates" once per image.
        if prior.v_tex is None or prior.t_tex_idx is None:
            raise RuntimeError(
                f"Consensus canonical mesh for {self.species} has no UV "
                f"chart (v_tex / t_tex_idx is None). Embedding L2="
                f"{consensus.norm().item():.3f}, n_images={len(image_ids)}."
            )

        save_consensus_mesh(self.output().path, prior, consensus, image_ids)

        summary = {
            "species": str(self.species),
            "n_identities": int(sampled["identity"].nunique()),
            "n_images": int(len(sampled)),
            "consensus_images_per_identity": n_per_id,  # 0 = unstratified
            "consensus_max_identities": max_identities,  # 0 = all
            "consensus_max_total_images": max_total,  # 0 = all (default 256)
            "consensus_seed": seed,
            "embedding_l2": float(consensus.norm().item()),
        }
        with atomic_write_path(str(self.summary_output_path())) as tmp:
            with open(tmp, "w") as f:
                json.dump(summary, f, indent=2, sort_keys=True)

        # Free Fauna weights and the rasterization context before the next
        # task picks up the GPU. Without this, the second FaunaInference
        # constructed by PreprocessSplitImages briefly co-resides with the
        # stale model on a 24 GB card and risks OOM during DMTet.
        del fauna, prior, stacked, consensus, embeddings
        import gc

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print(
            f"[canonical] species={self.species} n_ids={summary['n_identities']} "
            f"n_imgs={summary['n_images']} -> {self.output().path}"
        )


class PreprocessSplitImages(BaseTask):
    """Materialize preprocessed images + manifest for one species / split."""

    split = luigi.Parameter(default="test")

    # GPU is required when canonical UV or DRCT is configured; harmless when
    # only the CPU upscaler runs. Declaring it unconditionally keeps Luigi's
    # resource accounting honest under ``--workers > 1``.
    resources = {"gpu": 1}

    def output(self):
        return self.output_path("preprocess", str(self.split), "manifest.parquet")

    def image_output_dir(self) -> Path:
        return Path(self.output().path).parent / "images"

    def summary_output_path(self) -> Path:
        return Path(self.output().path).parent / "summary.json"

    def requires(self):
        cfg = self.species_cfg()
        if has_canonical_uv_step(cfg):
            return {
                "canonical_mesh": BuildSpeciesCanonical(
                    species=self.species,
                    data_root=self.data_root,
                    artifact_root=self.artifact_root,
                    config_path=self.config_path,
                    limit=self.limit,
                ),
            }
        return {}

    def run(self):
        cfg = self.species_cfg()
        steps = get_preprocess_steps(cfg)
        if not steps:
            raise RuntimeError(
                "PreprocessSplitImages requires non-empty preprocess_steps"
            )

        chain_steps, side_steps = split_chain_and_side_steps(steps)
        canonical_uv_step = next(
            (
                s
                for s in side_steps
                if str(s.get("op", "")).strip().lower() == "fauna_canonical_uv"
            ),
            None,
        )

        if canonical_uv_step is not None:
            # Pre-flight: surface bad canonical_uv config before loading
            # Fauna or starting the per-image loop.
            from ..preprocessing.canonical_uv.runtime import (
                validate_canonical_uv_step,
            )

            validate_canonical_uv_step(canonical_uv_step)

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
        canonical_uv_root = (
            Path(self.output().path).parent / "canonical_uv"
            if canonical_uv_step is not None
            else None
        )
        if canonical_uv_root is not None:
            canonical_uv_root.mkdir(parents=True, exist_ok=True)

        fauna_runtime = None
        canonical_uv_signature_path: Path | None = None
        canonical_uv_signature_payload: Dict[str, Any] | None = None
        if canonical_uv_step is not None:
            from ..preprocessing.canonical_uv import load_fauna_runtime

            reqs = self.requires()
            canonical_mesh_path = (
                reqs["canonical_mesh"].output().path
                if isinstance(reqs, dict) and "canonical_mesh" in reqs
                else None
            )
            fauna_runtime = load_fauna_runtime(
                checkpoint_path=cfg.get("fauna_checkpoint_path"),
                device=runtime["device"],
                fauna_root=cfg.get("fauna_root"),
                canonical_mesh_path=canonical_mesh_path,
            )

            # G: signature gates skip-by-existence on the canonical UV
            # PNGs. If anything upstream changes (consensus mesh rebuilt,
            # step config edited, Fauna checkpoint swapped), existing UV
            # PNGs are regenerated. Without this, mixed-topology UVs from
            # an older run can poison the manifest silently.
            canonical_uv_signature_path = canonical_uv_root / ".signature.json"
            canonical_uv_signature_payload = {
                "canonical_mesh_path": canonical_mesh_path or "",
                "canonical_mesh_mtime": (
                    os.path.getmtime(canonical_mesh_path)
                    if canonical_mesh_path and os.path.exists(canonical_mesh_path)
                    else 0.0
                ),
                "canonical_step": canonical_uv_step,
            }
            existing_signature: Dict[str, Any] | None = None
            if canonical_uv_signature_path.exists():
                try:
                    with open(canonical_uv_signature_path) as f:
                        existing_signature = json.load(f)
                except (OSError, json.JSONDecodeError):
                    existing_signature = None
            if existing_signature != canonical_uv_signature_payload:
                # Signature mismatch (or absent): wipe stale UV PNGs so
                # the per-image loop regenerates them rather than reusing
                # incompatible artefacts.
                stale = sorted(canonical_uv_root.rglob("*.png"))
                for p in stale:
                    try:
                        p.unlink()
                    except OSError:
                        pass
                if stale:
                    print(
                        f"[preprocess] canonical_uv signature mismatch at "
                        f"{canonical_uv_signature_path}; wiped "
                        f"{len(stale)} stale UV PNG(s)"
                    )

        sig = step_signature(steps)
        rows: List[Dict[str, Any]] = []
        modified_count = 0
        canonical_uv_failures = 0
        track_canonical_uv = canonical_uv_step is not None
        # Hoisted: stable across iterations of the per-image loop.
        failure_threshold = (
            int(canonical_uv_step.get("max_failures", 0))
            if canonical_uv_step is not None
            else 0
        )

        try:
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
                            src_img, chain_steps, runtime=runtime
                        )
                        out_w, out_h = out_img.size

                        canonical_uv_path = None
                        canonical_uv_paths: Dict[str, str] | None = None
                        canonical_uv_failed = False
                        if canonical_uv_step is not None:
                            from ..preprocessing.canonical_uv import (
                                apply_canonical_views,
                            )

                            rel_stem = Path(src_rel)
                            expected_views = None
                            try:
                                from ..preprocessing.canonical_uv.runtime import (
                                    canonical_view_key,
                                    _canonical_surfel_azimuths,
                                )

                                mode = (
                                    str(
                                        canonical_uv_step.get(
                                            "canonical_render_mode",
                                            canonical_uv_step.get(
                                                "render_mode", "surfel"
                                            ),
                                        )
                                    )
                                    .strip()
                                    .lower()
                                )
                                expected_views = (
                                    [
                                        canonical_view_key(az)
                                        for az in _canonical_surfel_azimuths(
                                            canonical_uv_step
                                        )
                                    ]
                                    if mode in {"surfel", "surfel_render"}
                                    else ["uv_atlas"]
                                )
                            except Exception:
                                expected_views = None

                            def _view_path(
                                view_key: str, stem: Path = rel_stem
                            ) -> Path:
                                suffix = (
                                    "" if view_key == "uv_atlas" else f"_{view_key}"
                                )
                                return (
                                    canonical_uv_root
                                    / stem.parent
                                    / f"{stem.stem}{suffix}.png"
                                )

                            if expected_views and all(
                                _view_path(v).exists() for v in expected_views
                            ):
                                canonical_uv_paths = {
                                    v: str(_view_path(v)) for v in expected_views
                                }
                                canonical_uv_path = canonical_uv_paths[
                                    expected_views[0]
                                ]
                            else:
                                try:
                                    uv_imgs = apply_canonical_views(
                                        src_img,
                                        fauna_runtime,
                                        canonical_uv_step,
                                    )
                                    canonical_uv_paths = {}
                                    for view_key, uv_img in uv_imgs.items():
                                        uv_out_abs = _view_path(view_key)
                                        uv_out_abs.parent.mkdir(
                                            parents=True, exist_ok=True
                                        )
                                        with atomic_write_path(
                                            str(uv_out_abs)
                                        ) as tmp_path:
                                            uv_img.save(tmp_path, format="PNG")
                                        canonical_uv_paths[view_key] = str(uv_out_abs)
                                    canonical_uv_path = next(
                                        iter(canonical_uv_paths.values())
                                    )
                                except Exception as exc:
                                    canonical_uv_failed = True
                                    canonical_uv_failures += 1
                                    print(
                                        f"[preprocess] canonical_uv failed for {src_rel}: {exc}"
                                    )
                                    if canonical_uv_failures > failure_threshold:
                                        raise RuntimeError(
                                            f"canonical_uv failed for {src_rel} "
                                            f"and total failures "
                                            f"({canonical_uv_failures}) exceeded "
                                            f"max_failures={failure_threshold}. "
                                            f"Default is 0; raise it explicitly "
                                            f"in the YAML if you want to tolerate "
                                            f"sporadic per-image failures."
                                        ) from exc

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

                    row_out: Dict[str, Any] = {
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
                    if track_canonical_uv:
                        row_out["canonical_uv_path"] = canonical_uv_path
                        row_out["canonical_uv_paths"] = (
                            json.dumps(canonical_uv_paths, sort_keys=True)
                            if canonical_uv_paths
                            else None
                        )
                        row_out["canonical_uv_failed"] = bool(canonical_uv_failed)
                    rows.append(row_out)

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
            if track_canonical_uv:
                summary["canonical_uv_failures"] = int(canonical_uv_failures)
                summary["canonical_uv_failure_fraction"] = float(
                    canonical_uv_failures / max(1, len(manifest))
                )
            with atomic_write_path(str(self.summary_output_path())) as tmp_path:
                with open(tmp_path, "w") as f:
                    json.dump(summary, f, indent=2, sort_keys=True)

            # Stamp the canonical_uv directory only on full success — if
            # we crashed mid-loop, the signature shouldn't claim the
            # partial UV set is consistent with the current consensus.
            if (
                canonical_uv_signature_path is not None
                and canonical_uv_signature_payload is not None
            ):
                with atomic_write_path(str(canonical_uv_signature_path)) as tmp_path:
                    with open(tmp_path, "w") as f:
                        json.dump(
                            canonical_uv_signature_payload,
                            f,
                            indent=2,
                            sort_keys=True,
                            default=str,
                        )
        finally:
            # Run cleanup whether the loop succeeded or raised. Without
            # this, a re-raised per-image failure leaves the Fauna model +
            # nvdiffrast context resident in a long-lived Luigi worker.
            if fauna_runtime is not None:
                try:
                    fauna_runtime.close()
                except Exception:
                    pass

        print(
            f"[preprocess] species={self.species} split={self.split} "
            f"modified={modified_count}/{len(manifest)} "
            f"summary={self.summary_output_path()}"
        )
