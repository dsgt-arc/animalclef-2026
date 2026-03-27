"""TurtleMagicPony: MagicPony with constrained turtle head SDF.

Monkey-patches the shape network (netShape) after MagicPony's __init__,
replacing the free-form CoordMLP SDF with an analytic turtle head SDF
parameterized by 9 anatomical values. Zero vendor code modifications.
"""

from __future__ import annotations

from .geometry import TurtleHeadGeometry


def build_turtle_model(cfg):
    """Build a MagicPony model with constrained turtle head geometry.

    Uses the standard MagicPony build path, then replaces the shape network.
    This avoids subclassing issues with config loading.
    """
    from model import build_model

    model = build_model(cfg)

    # Replace the free-form SDF with constrained turtle SDF
    old_shape = model.netBase.netShape
    model.netBase.netShape = TurtleHeadGeometry(
        grid_res=old_shape.grid_res,
        spatial_scale=old_shape.grid_scale,
        symmetrize=old_shape.symmetrize,
        jitter_grid=old_shape.jitter_grid,
    )

    return model
