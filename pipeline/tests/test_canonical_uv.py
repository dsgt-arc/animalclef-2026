"""Unit tests for canonical_uv module (CPU-only)."""

from __future__ import annotations

import pytest
import torch

from animalclef.preprocessing.canonical_uv.extract import (
    linear_to_srgb,
    srgb_to_linear,
    subdivide_mesh,
)
from animalclef.preprocessing.canonical_uv.render import (
    _splat_3d_to_uv_colors,
    make_orbit_mvp,
    render_surfel_cloud,
)


def test_srgb_linear_roundtrip():
    x = torch.linspace(0.0, 1.0, 17)
    y = linear_to_srgb(srgb_to_linear(x))
    assert torch.allclose(x, y, atol=1e-5)


def test_subdivide_mesh_one_level_quadruples_faces():
    # Single triangle in the XY plane.
    v_pos = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    t_pos_idx = torch.tensor([[0, 1, 2]], dtype=torch.long)

    v_new, t_new = subdivide_mesh(v_pos, t_pos_idx, levels=1)

    assert t_new.shape == (4, 3), "1 face → 4 sub-faces per Loop subdivision"
    assert v_new.shape[0] == 6, "Adds 3 midpoint vertices to the original 3"


def test_subdivide_mesh_zero_levels_is_identity():
    v_pos = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    t_pos_idx = torch.tensor([[0, 1, 2]], dtype=torch.long)

    v_new, t_new = subdivide_mesh(v_pos, t_pos_idx, levels=0)

    assert torch.equal(v_new, v_pos)
    assert torch.equal(t_new, t_pos_idx)


def test_splat_3d_to_uv_colors_copies_via_face_correspondence():
    """3D-vertex colors splat to UV slots via matching corner ordering."""
    # Two 3D vertices, one face referencing them.
    vertex_colors_3d = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    t_pos_idx = torch.tensor([[0, 1, 2]], dtype=torch.long)

    # UV chart has 4 vertices (one extra unused); face uses 0, 2, 3.
    t_tex_idx = torch.tensor([[0, 2, 3]], dtype=torch.long)

    out = _splat_3d_to_uv_colors(
        vertex_colors_3d, t_pos_idx, t_tex_idx, n_uv_vertices=4
    )

    # Corner 0 → UV slot 0 gets 3D-vertex 0's red.
    assert torch.equal(out[0], torch.tensor([1.0, 0.0, 0.0]))
    # Corner 1 → UV slot 2 gets 3D-vertex 1's green.
    assert torch.equal(out[2], torch.tensor([0.0, 1.0, 0.0]))
    # Corner 2 → UV slot 3 gets 3D-vertex 2's blue.
    assert torch.equal(out[3], torch.tensor([0.0, 0.0, 1.0]))
    # Unreferenced UV slot 1 stays zero.
    assert torch.equal(out[1], torch.zeros(3))


def test_splat_3d_to_uv_colors_seam_repetition():
    """A 3D vertex referenced by multiple UV slots gets its color in each."""
    vertex_colors_3d = torch.tensor([[1.0, 0.5, 0.25], [0.0, 0.0, 0.0]])
    # Two faces, both using 3D vertex 0 at corner 0; UV slots 0 and 1
    # are the seam pair (different UV positions, same 3D vertex).
    t_pos_idx = torch.tensor([[0, 1, 1], [0, 1, 1]], dtype=torch.long)
    t_tex_idx = torch.tensor([[0, 2, 2], [1, 2, 2]], dtype=torch.long)

    out = _splat_3d_to_uv_colors(
        vertex_colors_3d, t_pos_idx, t_tex_idx, n_uv_vertices=3
    )

    expected = torch.tensor([1.0, 0.5, 0.25])
    assert torch.equal(out[0], expected), "Seam-side A receives the 3D vertex color"
    assert torch.equal(out[1], expected), "Seam-side B receives the same color"


def test_apply_canonical_uv_raises_without_consensus_mesh():
    """Default mode must refuse to silently use per-image canonical."""
    from PIL import Image

    from animalclef.preprocessing.canonical_uv.runtime import (
        FaunaRuntime,
        apply_canonical_uv,
    )

    class _StubFauna:
        _canonical_prior = None
        device = "cpu"

    runtime = FaunaRuntime(fauna=_StubFauna())
    img = Image.new("RGB", (64, 64), (128, 128, 128))
    with pytest.raises(RuntimeError, match="no consensus mesh"):
        apply_canonical_uv(img, runtime, {"texture_resolution": 128})


def test_apply_canonical_uv_raises_on_uv_atlas_subdivide_before_gpu_work():
    """UV-atlas subdivide_levels > 0 should fail before any inference."""
    from PIL import Image

    from animalclef.preprocessing.canonical_uv.runtime import (
        FaunaRuntime,
        apply_canonical_uv,
    )

    class _StubFauna:
        _canonical_prior = "anything"  # would trip the consensus guard if reached
        device = "cpu"

        def preprocess_image(self, *a, **k):
            raise AssertionError("preprocess_image called before validation")

    runtime = FaunaRuntime(fauna=_StubFauna())
    img = Image.new("RGB", (64, 64), (128, 128, 128))
    with pytest.raises(ValueError, match="subdivide_levels"):
        apply_canonical_uv(
            img,
            runtime,
            {
                "texture_resolution": 128,
                "subdivide_levels": 1,
                "canonical_render_mode": "uv_atlas",
            },
        )


def test_render_surfel_cloud_draws_non_background_pixels():
    positions = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32)
    colors = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)
    mvp = torch.eye(4, dtype=torch.float32)

    img = render_surfel_cloud(
        positions,
        colors,
        mvp,
        resolution=(17, 17),
        bg_color=(0.15, 0.15, 0.15),
        point_size=3,
    )

    assert img.shape == (17, 17, 3)
    assert torch.allclose(img[8, 8], torch.tensor([1.0, 0.0, 0.0]))
    assert torch.allclose(img[0, 0], torch.tensor([0.15, 0.15, 0.15]))


def test_make_orbit_mvp_has_expected_shape():
    mvp = make_orbit_mvp([0.0, 0.0, 0.0], 2.5, azimuth_deg=90)
    assert mvp.shape == (4, 4)
    assert torch.isfinite(mvp).all()


@pytest.mark.gpu
def test_render_vertex_colors_to_uv_synthetic():
    """End-to-end render on a tiny synthetic mesh (requires CUDA + nvdiffrast)."""
    torch.cuda.is_available() or pytest.skip("CUDA not available")
    try:
        import nvdiffrast.torch as dr  # noqa: F401
    except ImportError:
        pytest.skip("nvdiffrast not installed")

    from animalclef.preprocessing.canonical_uv.render import (
        render_vertex_colors_to_uv,
    )

    device = torch.device("cuda")
    # A single triangle that covers most of the UV unit square.
    t_pos_idx = torch.tensor([[0, 1, 2]], dtype=torch.long, device=device)
    v_tex = torch.tensor([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]], device=device)
    t_tex_idx = torch.tensor([[0, 1, 2]], dtype=torch.long, device=device)
    vertex_colors = torch.tensor(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], device=device
    )

    ctx = dr.RasterizeCudaContext()
    img = render_vertex_colors_to_uv(
        vertex_colors, t_pos_idx, v_tex, t_tex_idx, ctx, resolution=64
    )

    assert img.shape == (64, 64, 3)
    # Center of the triangle should be roughly an even mix; not pure black.
    center = img[32, 32]
    assert center.sum() > 0.1
