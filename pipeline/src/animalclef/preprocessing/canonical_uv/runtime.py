"""Runtime API consumed by ``PreprocessSplitImages``.

Two-step lifecycle:

* :func:`load_fauna_runtime` is called once per task to load the Fauna
  checkpoint and create the nvdiffrast context.
* :func:`apply_canonical_uv` is called per image to produce a UV PIL.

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
    subdivide_levels = int(step.get("subdivide_levels", 0))
    if subdivide_levels != 0:
        raise ValueError(
            "subdivide_levels > 0 requires UV subdivision support which is "
            "not implemented yet; leave subdivide_levels at 0."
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
    """Run Fauna + reproject + UV render on a single PIL image.

    Args:
        img: Source PIL image (any resolution; original camera-trap pixels).
        runtime: Result of :func:`load_fauna_runtime`.
        step: Config dict from ``species_config.yaml``. Recognised keys:
            ``texture_resolution`` (int, default 512), ``subdivide_levels``
            (int, default 0), ``cos_threshold`` (float, default 0.2),
            ``bary_threshold`` (float, default 0.01).

    Returns:
        PIL ``RGB`` image of size ``texture_resolution × texture_resolution``.
        Raises on inference failure — the caller catches and records
        ``canonical_uv_failed=True``.
    """
    import torchvision.transforms.functional as TF

    from .extract import extract_vertex_colors
    from .render import render_vertex_colors_to_uv

    fauna = runtime.fauna

    # ── Validate config BEFORE any GPU work ──────────────────────────────
    validate_canonical_uv_step(step)

    texture_resolution = int(step.get("texture_resolution", 512))
    subdivide_levels = int(step.get("subdivide_levels", 0))
    cos_threshold = float(step.get("cos_threshold", 0.2))
    bary_threshold = float(step.get("bary_threshold", 0.01))
    allow_per_image_canonical = bool(step.get("allow_per_image_canonical", False))

    if fauna._canonical_prior is None and not allow_per_image_canonical:
        # Without a consensus mesh, every image gets its own DMTet topology
        # and UV layouts drift between images — defeating the entire point
        # of canonical-UV matching. Refuse to run silently.
        raise RuntimeError(
            "apply_canonical_uv: no consensus mesh attached to FaunaRuntime. "
            "Run BuildSpeciesCanonical first and pass canonical_mesh_path to "
            "load_fauna_runtime, or explicitly set "
            "step['allow_per_image_canonical']=True for diagnostic use."
        )

    pil_rgb = img.convert("RGB")

    # H: cap the rasterization input. nvdiffrast allocates several
    # full-resolution float buffers (face IDs + barycentrics + per-pixel
    # normals/positions) per image — 4-8 MP camera-trap inputs OOM mid-job.
    # Default 1024 keeps a balance between detail and headroom; users can
    # tune via canonical_uv_max_input_dim in the YAML step.
    max_input_dim = int(step.get("canonical_uv_max_input_dim", 1024))
    if max_input_dim > 0 and max(pil_rgb.size) > max_input_dim:
        from PIL import Image as _Image

        ratio = max_input_dim / max(pil_rgb.size)
        new_size = (
            max(1, int(round(pil_rgb.size[0] * ratio))),
            max(1, int(round(pil_rgb.size[1] * ratio))),
        )
        pil_rgb = pil_rgb.resize(new_size, _Image.Resampling.LANCZOS)

    # Resized batch for Fauna inference.
    fauna_input = fauna.preprocess_image(pil_rgb)

    # Full-resolution tensor for reprojection (after the cap above).
    highres = TF.to_tensor(pil_rgb).unsqueeze(0).to(fauna.device, non_blocking=True)

    if fauna._canonical_prior is not None:
        # Use shared consensus topology — UVs are comparable across images.
        fauna_outputs = fauna.infer_with_canonical(fauna_input)
    else:
        # Per-image canonical (diagnostic only; UV layout drifts). Reachable
        # only when allow_per_image_canonical is explicitly set above.
        fauna_outputs = fauna.infer(fauna_input)

    prior_shape = fauna_outputs["prior_shape"]
    if prior_shape.v_tex is None or prior_shape.t_tex_idx is None:
        raise RuntimeError(
            "Fauna prior_shape lacks UV coordinates (v_tex / t_tex_idx). "
            "Cannot render canonical UV."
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
    return Image.fromarray(arr, mode="RGB")
