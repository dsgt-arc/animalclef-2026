"""TurtleMagicPony: MagicPony with constrained turtle head SDF.

Monkey-patches the shape network (netShape) after MagicPony's __init__,
replacing the free-form CoordMLP SDF with an analytic turtle head SDF.
Zero vendor code modifications.

Two geometry options:
- v3: TurtleHeadGeometry (full ellipsoid, 9 params)
- v4: QuarterDomeGeometry (open back/bottom, 4 params)
"""

from __future__ import annotations

from .geometry import QuarterDomeGeometry, TurtleHeadGeometry


def build_turtle_model(cfg, geometry="ellipsoid"):
    """Build a MagicPony model with constrained turtle head geometry.

    Args:
        cfg: model config from Hydra
        geometry: "ellipsoid" (v3) or "dome" (v4)
    """
    from model import build_model

    model = build_model(cfg)

    old_shape = model.netBase.netShape
    kwargs = dict(
        grid_res=old_shape.grid_res,
        spatial_scale=old_shape.grid_scale,
        symmetrize=old_shape.symmetrize,
        jitter_grid=old_shape.jitter_grid,
    )

    if geometry == "dome":
        model.netBase.netShape = QuarterDomeGeometry(**kwargs)
    else:
        model.netBase.netShape = TurtleHeadGeometry(**kwargs)

    return model
