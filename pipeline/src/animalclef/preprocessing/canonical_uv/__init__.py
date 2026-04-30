"""Per-image canonical UV reprojection via Fauna3D.

Fauna estimates a quadruped mesh and pose for each image; we then rasterize
the source pixels at full resolution onto that mesh, accumulate per-vertex
colors with a viewing-angle weight, and render the result back into the
mesh's UV chart. The output is a 512x512 PNG that places anatomically
matching regions at consistent UV coordinates across poses, enabling
local-feature matching in pose-normalized space.

This module is opt-in via the ``fauna_canonical_uv`` preprocessing op in
``species_config.yaml``. All heavy dependencies (nvdiffrast, hydra,
pytorch3d) are imported lazily so the pipeline package installs cleanly
without GPU extras.
"""

from .runtime import apply_canonical_uv, apply_canonical_views, load_fauna_runtime

__all__ = ["apply_canonical_uv", "apply_canonical_views", "load_fauna_runtime"]
