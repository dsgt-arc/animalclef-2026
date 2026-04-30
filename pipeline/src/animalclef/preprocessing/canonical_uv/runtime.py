"""Runtime API consumed by ``PreprocessSplitImages``.

Two-step lifecycle:

* :func:`load_fauna_runtime` is called once per task to load the Fauna
  checkpoint and create the nvdiffrast context.
* :func:`apply_canonical_uv` is called per image to produce a canonical
  local-matching PIL. Default output is a single fixed-view surfel render;
  legacy sparse DMTet UV-atlas rendering remains available for diagnostics.

Imports of nvdiffrast / hydra / Fauna are deferred to first use so the
pipeline package keeps working on CPU-only installs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import numpy as np
from PIL import Image


@dataclass
class FaunaRuntime:
    """Bundle of the Fauna inference object plus rasterization context."""

    fauna: Any  # FaunaInference, but typed loosely so importers don't pull torch.

    def close(self) -> None:
        """Drop heavy GPU references and prompt the allocator to release.

        We deliberately null the canonical mesh too — without that, a Luigi
        worker reusing this runtime across tasks holds onto Fauna's prior
        shape after the task that built it has finished.
        """
        self.fauna._model = None
        self.fauna._ctx = None
        self.fauna._canonical_prior = None
        import gc

        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:  # pragma: no cover
            pass


def validate_canonical_uv_step(step: Dict[str, Any]) -> None:
    """Pre-flight validation of a ``fauna_canonical_uv`` step.

    Called at the top of every Luigi task that loads the Fauna model so a
    bad config (unsupported ``subdivide_levels``, malformed thresholds)
    fails before any GPU work, not after a consensus DMTet build or the
    first per-image inference.

    Raises ``ValueError`` for unrecoverable config errors.
    """
    render_mode = (
        str(step.get("canonical_render_mode", step.get("render_mode", "surfel")))
        .strip()
        .lower()
    )
    if render_mode not in {"surfel", "surfel_render", "uv_atlas", "uv", "atlas"}:
        raise ValueError(
            "canonical_render_mode/render_mode must be one of "
            "{'surfel', 'uv_atlas'}; got "
            f"{render_mode!r}."
        )
    subdivide_levels = int(step.get("subdivide_levels", 0))
    if subdivide_levels < 0 or subdivide_levels > 3:
        raise ValueError(f"subdivide_levels must be in [0, 3]; got {subdivide_levels}.")
    if render_mode in {"uv_atlas", "uv", "atlas"} and subdivide_levels != 0:
        raise ValueError(
            "subdivide_levels > 0 requires UV subdivision support in uv_atlas "
            "mode; use canonical_render_mode=surfel or leave subdivide_levels "
            "at 0."
        )
    cos_threshold = float(step.get("cos_threshold", 0.2))
    if not 0.0 <= cos_threshold <= 1.0:
        raise ValueError(f"cos_threshold must be in [0, 1]; got {cos_threshold}.")
    bary_threshold = float(step.get("bary_threshold", 0.01))
    if not 0.0 <= bary_threshold <= 1.0:
        raise ValueError(f"bary_threshold must be in [0, 1]; got {bary_threshold}.")
    texture_resolution = int(step.get("texture_resolution", 512))
    if texture_resolution <= 0 or texture_resolution > 4096:
        raise ValueError(
            f"texture_resolution must be in (0, 4096]; got {texture_resolution}."
        )
    point_size = int(step.get("surfel_point_size", step.get("point_size", 3)))
    if point_size <= 0 or point_size > 31:
        raise ValueError(f"surfel_point_size must be in [1, 31]; got {point_size}.")
    azimuths = _canonical_surfel_azimuths(step)
    if len(azimuths) > 8:
        raise ValueError(
            "surfel_azimuths supports at most 8 views to cap preprocessing cost."
        )
    for az in azimuths:
        if not -360.0 <= az <= 360.0:
            raise ValueError(f"surfel azimuth must be in [-360, 360]; got {az}.")


def _canonical_surfel_azimuths(step: Dict[str, Any]) -> list[float]:
    raw = step.get("surfel_azimuths", None)
    if raw is None:
        return [float(step.get("surfel_azimuth_deg", 90.0))]
    if not isinstance(raw, (list, tuple)) or len(raw) == 0:
        raise ValueError("surfel_azimuths must be a non-empty list of degrees")
    return [float(x) for x in raw]


def canonical_view_key(azimuth_deg: float) -> str:
    """Stable manifest key / filename suffix for a surfel camera azimuth."""
    az = int(round(float(azimuth_deg))) % 360
    return f"az{az:03d}"


def load_fauna_runtime(
    checkpoint_path: str | Path | None = None,
    device: str | None = None,
    fauna_root: str | Path | None = None,
    canonical_mesh_path: str | Path | None = None,
) -> FaunaRuntime:
    """Construct a :class:`FaunaRuntime`.

    If ``canonical_mesh_path`` is supplied, the Fauna model is loaded eagerly
    (so its ``sys.path`` injection runs) and the consensus mesh is unpickled
    and attached. Subsequent :func:`apply_canonical_uv` calls use
    ``infer_with_canonical`` against that shared mesh — every UV PNG ends up
    in the same chart layout.

    Pass ``canonical_mesh_path=None`` only for diagnostic / one-off use. In
    that mode :func:`apply_canonical_uv` will raise unless the caller
    explicitly opts in to per-image canonical inference via
    ``step["allow_per_image_canonical"] = True`` — production runs MUST go
    through :class:`~animalclef.tasks.preprocessing.BuildSpeciesCanonical`.
    """
    try:
        from .fauna import FaunaInference, load_consensus_mesh
    except ImportError as exc:  # pragma: no cover - exercised on minimal install
        raise RuntimeError(
            "Canonical-UV preprocessing requires the Fauna runtime. Install "
            "the pipeline GPU extras: `uv sync --extra fauna` and ensure "
            "vendor/3DAnimals is checked out."
        ) from exc

    fauna = FaunaInference(
        checkpoint_path=checkpoint_path,
        device=device,
        fauna_root=fauna_root,
    )

    if canonical_mesh_path is not None:
        # Force model load so ``vendor/3DAnimals`` is on sys.path before we
        # unpickle the canonical mesh (its class lives there).
        _ = fauna.model
        payload = load_consensus_mesh(canonical_mesh_path, device=fauna.device)
        prior = payload["prior_shape"]
        # Move every tensor attribute on the mesh to the target device.
        # We deliberately do NOT swallow exceptions here — a stale or
        # malformed Mesh class should fail at load time, not silently in
        # netInstance with a device-mismatch error five frames deep.
        prior = _move_mesh_to_device(prior, fauna.device)
        fauna.set_canonical(prior)

    return FaunaRuntime(fauna=fauna)


def _move_mesh_to_device(mesh, device):
    """Move every tensor attribute on a Fauna Mesh to ``device``.

    Walks ``vars(mesh)`` and moves each tensor it finds. Non-tensor
    attributes (Fauna's ``Mesh.material`` is a ``nn.Module`` — its inner
    parameters do come along when ``netInstance`` runs forward, so we
    don't need to descend) are left alone. Raises ``TypeError`` only when
    the object has no ``__dict__`` (e.g. someone passed a torch.Tensor by
    mistake), since we have nothing to walk.
    """
    import torch

    state = getattr(mesh, "__dict__", None)
    if state is None:
        raise TypeError(
            f"Cannot move mesh of type {type(mesh)!r} to device: no __dict__"
        )
    for attr, val in list(state.items()):
        if torch.is_tensor(val):
            state[attr] = val.to(device)
    return mesh


def apply_canonical_uv(
    img: Image.Image,
    runtime: FaunaRuntime,
    step: Dict[str, Any],
) -> Image.Image:
    """Run Fauna + reproject + canonical surfel/UV render for one image.

    Args:
        img: Source PIL image (any resolution; original camera-trap pixels).
        runtime: Result of :func:`load_fauna_runtime`.
        step: Config dict from ``species_config.yaml``. Recognised keys:
            ``canonical_render_mode`` (``surfel`` default, or ``uv_atlas``),
            ``texture_resolution`` (int, default 512), ``subdivide_levels``
            (int, default 0), ``cos_threshold`` (float, default 0.2),
            ``bary_threshold`` (float, default 0.01), plus surfel camera keys
            such as ``surfel_azimuth_deg`` and ``surfel_point_size``.

    Returns:
        PIL ``RGB`` image of size ``texture_resolution × texture_resolution``.
        Raises on inference failure — the caller catches and records
        ``canonical_uv_failed=True``.
    """
    views = apply_canonical_views(img, runtime, step)
    return next(iter(views.values()))


def apply_canonical_views(
    img: Image.Image,
    runtime: FaunaRuntime,
    step: Dict[str, Any],
) -> Dict[str, Image.Image]:
    """Run Fauna once and render one or more canonical local-match images."""
    import torchvision.transforms.functional as TF

    from .extract import extract_surfels, extract_vertex_colors
    from .render import (
        make_orbit_mvp,
        render_surfel_cloud,
        render_vertex_colors_to_uv,
    )

    fauna = runtime.fauna

    # ── Validate config BEFORE any GPU work ──────────────────────────────
    validate_canonical_uv_step(step)

    texture_resolution = int(step.get("texture_resolution", 512))
    subdivide_levels = int(step.get("subdivide_levels", 0))
    cos_threshold = float(step.get("cos_threshold", 0.2))
    bary_threshold = float(step.get("bary_threshold", 0.01))
    render_mode = (
        str(step.get("canonical_render_mode", step.get("render_mode", "surfel")))
        .strip()
        .lower()
    )
    allow_per_image_canonical = bool(step.get("allow_per_image_canonical", False))

    if fauna._canonical_prior is None and not allow_per_image_canonical:
        # Without a consensus mesh, every image gets its own DMTet topology
        # and UV layouts drift between images — defeating canonical matching.
        raise RuntimeError(
            "apply_canonical_uv: no consensus mesh attached to FaunaRuntime. "
            "Run BuildSpeciesCanonical first and pass canonical_mesh_path to "
            "load_fauna_runtime, or explicitly set "
            "step['allow_per_image_canonical']=True for diagnostic use."
        )

    pil_rgb = img.convert("RGB")
    max_input_dim = int(step.get("canonical_uv_max_input_dim", 1024))
    if max_input_dim > 0 and max(pil_rgb.size) > max_input_dim:
        from PIL import Image as _Image

        ratio = max_input_dim / max(pil_rgb.size)
        new_size = (
            max(1, int(round(pil_rgb.size[0] * ratio))),
            max(1, int(round(pil_rgb.size[1] * ratio))),
        )
        pil_rgb = pil_rgb.resize(new_size, _Image.Resampling.LANCZOS)

    fauna_input = fauna.preprocess_image(pil_rgb)
    highres = TF.to_tensor(pil_rgb).unsqueeze(0).to(fauna.device, non_blocking=True)

    if fauna._canonical_prior is not None:
        fauna_outputs = fauna.infer_with_canonical(fauna_input)
    else:
        fauna_outputs = fauna.infer(fauna_input)

    prior_shape = fauna_outputs["prior_shape"]

    if render_mode in {"surfel", "surfel_render"}:
        surfels = extract_surfels(
            fauna_outputs,
            highres,
            fauna.ctx,
            subdivide_levels=subdivide_levels,
            cos_threshold=cos_threshold,
            bary_threshold=bary_threshold,
        )

        v_pos = prior_shape.v_pos[0]
        v_min = v_pos.min(dim=0).values
        v_max = v_pos.max(dim=0).values
        center = ((v_min + v_max) / 2).detach().cpu().tolist()
        extent = (v_max - v_min).detach().cpu()
        distance_scale = float(step.get("surfel_camera_distance_scale", 2.5))
        distance = max(float(extent.max().item()) * distance_scale, 1e-3)
        bg_raw = step.get("surfel_bg_color", [0.15, 0.15, 0.15])
        if not isinstance(bg_raw, (list, tuple)) or len(bg_raw) != 3:
            raise ValueError("surfel_bg_color must be a 3-element RGB list")
        bg_color = tuple(float(x) for x in bg_raw)
        point_size = int(step.get("surfel_point_size", step.get("point_size", 3)))
        out: Dict[str, Image.Image] = {}
        for az in _canonical_surfel_azimuths(step):
            mvp = make_orbit_mvp(
                center,
                distance,
                azimuth_deg=az,
                elevation_deg=float(step.get("surfel_elevation_deg", 15.0)),
                fov_deg=float(step.get("surfel_fov_deg", 25.0)),
            )
            render = render_surfel_cloud(
                surfels.canonical_pos,
                surfels.color_srgb,
                mvp,
                resolution=(texture_resolution, texture_resolution),
                bg_color=bg_color,
                point_size=point_size,
            )
            arr = (render.detach().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
            out[canonical_view_key(az)] = Image.fromarray(arr, mode="RGB")
        return out

    if prior_shape.v_tex is None or prior_shape.t_tex_idx is None:
        raise RuntimeError(
            "Fauna prior_shape lacks UV coordinates (v_tex / t_tex_idx). "
            "Cannot render canonical UV atlas."
        )

    vertex_colors, _vertex_weights, _v_canon, _faces_canon = extract_vertex_colors(
        fauna_outputs,
        highres,
        fauna.ctx,
        subdivide_levels=subdivide_levels,
        cos_threshold=cos_threshold,
        bary_threshold=bary_threshold,
    )

    uv_render = render_vertex_colors_to_uv(
        vertex_colors,
        prior_shape.t_pos_idx[0],
        prior_shape.v_tex[0],
        prior_shape.t_tex_idx[0],
        fauna.ctx,
        resolution=texture_resolution,
        apply_srgb=True,
    )

    arr = (uv_render.detach().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    return {"uv_atlas": Image.fromarray(arr, mode="RGB")}
