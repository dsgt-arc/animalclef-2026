"""Tests for extract.py — subdivision, color space, I/O."""

import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from gaussian_fusion.extract import (
    VertexColorResult,
    linear_to_srgb,
    load_highres_image,
    load_vertex_colors,
    save_vertex_colors,
    srgb_to_linear,
    subdivide_mesh,
)


class TestColorSpace:
    def test_srgb_linear_roundtrip(self):
        """sRGB -> linear -> sRGB should be identity."""
        x = torch.linspace(0, 1, 256)
        roundtrip = linear_to_srgb(srgb_to_linear(x))
        assert torch.allclose(x, roundtrip, atol=1e-5)

    def test_srgb_to_linear_black_white(self):
        """Black and white are fixed points."""
        assert srgb_to_linear(torch.tensor(0.0)).item() == pytest.approx(0.0, abs=1e-7)
        assert srgb_to_linear(torch.tensor(1.0)).item() == pytest.approx(1.0, abs=1e-5)

    def test_linear_to_srgb_midtone(self):
        """Linear 0.5 should map to sRGB ~0.735."""
        result = linear_to_srgb(torch.tensor(0.5)).item()
        assert 0.7 < result < 0.8


class TestSubdivision:
    @pytest.fixture
    def triangle(self):
        """Simple single triangle."""
        v_pos = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        t_pos_idx = torch.tensor([[0, 1, 2]], dtype=torch.long)
        return v_pos, t_pos_idx

    @pytest.fixture
    def tetrahedron(self):
        """4-face tetrahedron."""
        v_pos = torch.tensor(
            [
                [1.0, 1.0, 1.0],
                [-1.0, -1.0, 1.0],
                [-1.0, 1.0, -1.0],
                [1.0, -1.0, -1.0],
            ]
        )
        t_pos_idx = torch.tensor(
            [[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]], dtype=torch.long
        )
        return v_pos, t_pos_idx

    def test_subdivide_single_triangle_level1(self, triangle):
        v_pos, t_pos_idx = triangle
        new_v, new_f, new_n = subdivide_mesh(v_pos, t_pos_idx, levels=1)
        # 1 triangle -> 4 faces, 3 original + 3 midpoints = 6 vertices
        assert new_f.shape[0] == 4
        assert new_v.shape[0] == 6

    def test_subdivide_vertex_count_scaling(self, triangle):
        """Vertex count increases predictably with subdivision."""
        v_pos, t_pos_idx = triangle

        v1, f1, _ = subdivide_mesh(v_pos, t_pos_idx, levels=1)
        v2, f2, _ = subdivide_mesh(v_pos, t_pos_idx, levels=2)

        # Level 1: 6 vertices, 4 faces
        assert f1.shape[0] == 4
        # Level 2: 4 faces -> 16 faces
        assert f2.shape[0] == 16
        # Vertex count should increase
        assert v2.shape[0] > v1.shape[0]

    def test_subdivide_topology_consistent(self, tetrahedron):
        """Same input always produces same output (deterministic)."""
        v_pos, t_pos_idx = tetrahedron
        v1, f1, n1 = subdivide_mesh(v_pos, t_pos_idx, levels=2)
        v2, f2, n2 = subdivide_mesh(v_pos, t_pos_idx, levels=2)
        assert torch.allclose(v1, v2)
        assert torch.equal(f1, f2)

    def test_subdivide_normals_computed(self, triangle):
        """Subdivision returns normals."""
        v_pos, t_pos_idx = triangle
        _, _, nrm = subdivide_mesh(v_pos, t_pos_idx, levels=1)
        assert nrm is not None
        assert nrm.shape[1] == 3
        # Normals should be unit length
        norms = nrm.norm(dim=1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


class TestVertexColorIO:
    def test_save_load_roundtrip(self):
        """npz serialization roundtrip preserves data."""
        V = 100
        result = VertexColorResult(
            colors=np.random.rand(V, 3).astype(np.float32),
            weights=np.random.rand(V).astype(np.float32),
            positions=np.random.rand(V, 3).astype(np.float32),
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test.npz"
            save_vertex_colors(result, path)
            loaded = load_vertex_colors(path)

        np.testing.assert_array_almost_equal(loaded.colors, result.colors)
        np.testing.assert_array_almost_equal(loaded.weights, result.weights)
        np.testing.assert_array_almost_equal(loaded.positions, result.positions)

    def test_vertex_color_result_shapes(self):
        """VertexColorResult validates shapes."""
        V = 50
        result = VertexColorResult(
            colors=np.zeros((V, 3), dtype=np.float32),
            weights=np.zeros(V, dtype=np.float32),
            positions=np.zeros((V, 3), dtype=np.float32),
        )
        assert result.colors.shape == (V, 3)
        assert result.weights.shape == (V,)
        assert result.positions.shape == (V, 3)


class TestLoadHighresImage:
    def test_load_highres_image(self, tmp_path):
        """Loading a PIL image returns correct tensor shape."""
        from PIL import Image

        img = Image.fromarray(np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8))
        img_path = tmp_path / "test.png"
        img.save(img_path)

        tensor = load_highres_image(img_path, device=torch.device("cpu"))
        assert tensor.shape == (1, 3, 480, 640)
        assert tensor.dtype == torch.float32
        assert tensor.min() >= 0.0
        assert tensor.max() <= 1.0
