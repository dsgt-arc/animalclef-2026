"""Tests for render.py — camera, rendering."""

import pytest
import torch

from gaussian_fusion.render import make_orbit_mvp


class TestMakeOrbitMvp:
    def test_shape(self):
        """MVP is a 4x4 matrix."""
        mvp = make_orbit_mvp([0, 0, 0], 2.0, 0.0)
        assert mvp.shape == (4, 4)

    def test_different_azimuths_different_mvp(self):
        """Different azimuths produce different matrices."""
        mvp0 = make_orbit_mvp([0, 0, 0], 2.0, 0.0)
        mvp90 = make_orbit_mvp([0, 0, 0], 2.0, 90.0)
        assert not torch.allclose(mvp0, mvp90)

    def test_opposite_azimuths_differ(self):
        """Front and back views differ."""
        front = make_orbit_mvp([0, 0, 0], 2.0, 0.0)
        back = make_orbit_mvp([0, 0, 0], 2.0, 180.0)
        assert not torch.allclose(front, back)

    def test_dtype(self):
        """MVP should be float32."""
        mvp = make_orbit_mvp([0, 0, 0], 2.0, 45.0)
        assert mvp.dtype == torch.float32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestRenderSimpleTriangle:
    def test_render_produces_pixels(self):
        """Rendering a colored triangle produces non-background pixels."""
        import nvdiffrast.torch as dr

        from gaussian_fusion.render import render_vertex_colored_mesh

        device = torch.device("cuda")
        ctx = dr.RasterizeCudaContext()

        # Triangle covering part of the view
        v_pos = torch.tensor(
            [[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.0, 0.5, 0.0]],
            device=device,
        )
        t_pos_idx = torch.tensor([[0, 1, 2]], dtype=torch.int32, device=device)
        vertex_colors = torch.tensor(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            device=device,
        )

        mvp = make_orbit_mvp([0, 0, 0], 2.0, 0.0, elevation_deg=0, fov_deg=45).to(
            device
        )

        result = render_vertex_colored_mesh(
            v_pos, t_pos_idx, vertex_colors, mvp, ctx, (128, 128)
        )

        assert result.shape == (128, 128, 3)

        # Background is 0.15; some pixels should differ
        bg = torch.full((3,), 0.15, device=device)
        non_bg = (result - bg).abs().sum(dim=-1) > 0.01
        assert non_bg.any(), "Triangle should produce visible pixels"
