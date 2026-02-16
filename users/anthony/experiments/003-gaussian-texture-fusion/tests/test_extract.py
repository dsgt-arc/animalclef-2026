"""Tests for extract.py — subdivision, color space, surfel I/O."""

import numpy as np
import pytest
import torch

from gaussian_fusion.extract import (
    SurfelCloud,
    linear_to_srgb,
    load_highres_image,
    load_surfels,
    save_surfels,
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


class TestSurfelIO:
    def test_save_load_roundtrip(self, tmp_path):
        """npz serialization roundtrip preserves data."""
        N = 100
        cloud = SurfelCloud(
            canonical_pos=np.random.rand(N, 3).astype(np.float32),
            canonical_normal=np.random.rand(N, 3).astype(np.float32),
            color=np.random.rand(N, 3).astype(np.float32),
            weight=np.random.rand(N).astype(np.float32),
            image_id="img_18002",
            num_raw_pixels=5000,
        )

        path = tmp_path / "test.npz"
        save_surfels(cloud, path)
        loaded = load_surfels(path)

        np.testing.assert_array_almost_equal(loaded.canonical_pos, cloud.canonical_pos)
        np.testing.assert_array_almost_equal(
            loaded.canonical_normal, cloud.canonical_normal
        )
        np.testing.assert_array_almost_equal(loaded.color, cloud.color)
        np.testing.assert_array_almost_equal(loaded.weight, cloud.weight)
        assert loaded.image_id == cloud.image_id
        assert loaded.num_raw_pixels == cloud.num_raw_pixels

    def test_surfel_cloud_shapes(self):
        """SurfelCloud fields have consistent shapes."""
        N = 50
        cloud = SurfelCloud(
            canonical_pos=np.zeros((N, 3), dtype=np.float32),
            canonical_normal=np.zeros((N, 3), dtype=np.float32),
            color=np.zeros((N, 3), dtype=np.float32),
            weight=np.zeros(N, dtype=np.float32),
            image_id="test",
            num_raw_pixels=N,
        )
        assert cloud.canonical_pos.shape == (N, 3)
        assert cloud.canonical_normal.shape == (N, 3)
        assert cloud.color.shape == (N, 3)
        assert cloud.weight.shape == (N,)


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
