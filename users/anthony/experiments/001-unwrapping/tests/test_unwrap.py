"""Tests for texture unwrapping."""

import numpy as np


class TestPixelGrid:
    """Tests for pixel grid creation."""

    def test_import(self):
        """Test module import."""
        from unwrapping.unwrap import create_pixel_grid

        assert create_pixel_grid is not None

    def test_shape(self):
        """Test output shape is correct."""
        from unwrapping.unwrap import create_pixel_grid

        grid = create_pixel_grid(100, 200)

        assert grid.shape == (100, 200, 2)

    def test_normalized_range(self):
        """Test normalized coordinates are in [0, 1]."""
        from unwrapping.unwrap import create_pixel_grid

        grid = create_pixel_grid(100, 200, normalize=True)

        assert grid.min() >= 0
        assert grid.max() <= 1

        # Check corners
        assert np.allclose(grid[0, 0], [0, 0])
        assert np.allclose(grid[0, -1], [1, 0])
        assert np.allclose(grid[-1, 0], [0, 1])
        assert np.allclose(grid[-1, -1], [1, 1])

    def test_unnormalized(self):
        """Test unnormalized coordinates."""
        from unwrapping.unwrap import create_pixel_grid

        grid = create_pixel_grid(100, 200, normalize=False)

        assert grid[0, 0, 0] == 0  # x at top-left
        assert grid[0, 0, 1] == 0  # y at top-left
        assert grid[0, -1, 0] == 199  # x at top-right
        assert grid[-1, 0, 1] == 99  # y at bottom-left


class TestBarycentricCoords:
    """Tests for barycentric coordinate computation."""

    def test_import(self):
        """Test module import."""
        from unwrapping.unwrap import compute_barycentric_coords

        assert compute_barycentric_coords is not None

    def test_inside_triangle(self):
        """Test points inside triangle have valid barycentric coords."""
        from unwrapping.unwrap import compute_barycentric_coords

        # Simple triangle
        points = np.array([[0, 0], [1, 0], [0.5, 1]], dtype=np.float32)
        triangles = np.array([[0, 1, 2]])

        # Point at centroid
        query = np.array([[0.5, 0.333]], dtype=np.float32)

        bary, tri_idx = compute_barycentric_coords(points, triangles, query)

        # Should be inside triangle 0
        assert tri_idx[0] >= 0

        # Barycentric coords should sum to 1
        assert np.allclose(bary[0].sum(), 1.0, atol=0.1)

        # All coords should be non-negative (point is inside)
        assert np.all(bary[0] >= -0.1)

    def test_outside_triangle(self):
        """Test points outside triangle return -1."""
        from unwrapping.unwrap import compute_barycentric_coords

        points = np.array([[0, 0], [1, 0], [0.5, 1]], dtype=np.float32)
        triangles = np.array([[0, 1, 2]])

        # Point clearly outside
        query = np.array([[5, 5]], dtype=np.float32)

        _, tri_idx = compute_barycentric_coords(points, triangles, query)

        assert tri_idx[0] == -1


class TestInterpolateColors:
    """Tests for color interpolation."""

    def test_import(self):
        """Test module import."""
        from unwrapping.unwrap import interpolate_colors

        assert interpolate_colors is not None

    def test_simple_interpolation(self):
        """Test interpolation with simple inputs."""
        from unwrapping.unwrap import interpolate_colors

        # Create a simple 4x4 image
        colors = np.zeros((4, 4, 3), dtype=np.uint8)
        colors[1:3, 1:3] = [255, 0, 0]  # Red square in center

        # UV coords that map center to output
        uv_coords = np.zeros((4, 4, 2), dtype=np.float32)
        uv_coords[1:3, 1:3, 0] = [[0.25, 0.75], [0.25, 0.75]]
        uv_coords[1:3, 1:3, 1] = [[0.25, 0.25], [0.75, 0.75]]

        # Mask for valid pixels
        mask = np.zeros((4, 4), dtype=bool)
        mask[1:3, 1:3] = True

        texture = interpolate_colors(colors, uv_coords, mask, output_size=(8, 8))

        assert texture.shape == (8, 8, 3)
        assert texture.dtype == np.uint8

    def test_empty_mask(self):
        """Test with empty mask returns black image."""
        from unwrapping.unwrap import interpolate_colors

        colors = np.random.randint(0, 256, (10, 10, 3), dtype=np.uint8)
        uv_coords = np.random.rand(10, 10, 2).astype(np.float32)
        mask = np.zeros((10, 10), dtype=bool)

        texture = interpolate_colors(colors, uv_coords, mask, output_size=(16, 16))

        assert texture.shape == (16, 16, 3)
        # Should be all black (no valid pixels)
        assert texture.max() == 0


class TestUnwrapTexture:
    """Tests for full texture unwrapping."""

    def test_import(self):
        """Test module import."""
        from unwrapping.unwrap import unwrap_texture

        assert unwrap_texture is not None

    def test_basic_unwrap(self):
        """Test basic unwrapping functionality."""
        from unwrapping.unwrap import unwrap_texture

        # Create test image with pattern
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        image[16:48, 16:48] = [255, 128, 64]  # Colored region

        # Create identity UV mapping (scaled)
        h, w = image.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        uv_coords = np.stack([xx / w, yy / h], axis=-1).astype(np.float32)

        texture = unwrap_texture(image, uv_coords, output_size=(32, 32))

        assert texture.shape == (32, 32, 3)
        assert texture.dtype == np.uint8

    def test_with_mask(self):
        """Test unwrapping with explicit mask."""
        from unwrapping.unwrap import unwrap_texture

        image = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)

        h, w = image.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        uv_coords = np.stack([xx / w, yy / h], axis=-1).astype(np.float32)

        # Circular mask
        cy, cx = h // 2, w // 2
        radius = 20
        mask = ((yy - cy) ** 2 + (xx - cx) ** 2) < radius**2

        texture = unwrap_texture(image, uv_coords, mask=mask, output_size=(32, 32))

        assert texture.shape == (32, 32, 3)


class TestBatchUnwrap:
    """Tests for batch unwrapping."""

    def test_import(self):
        """Test module import."""
        from unwrapping.unwrap import batch_unwrap

        assert batch_unwrap is not None

    def test_batch_processing(self):
        """Test batch unwrapping multiple images."""
        from unwrapping.unwrap import batch_unwrap

        # Create batch of test images
        n_images = 3
        images = [
            np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
            for _ in range(n_images)
        ]

        h, w = 64, 64
        yy, xx = np.mgrid[0:h, 0:w]
        uv_template = np.stack([xx / w, yy / h], axis=-1).astype(np.float32)
        uv_coords_list = [
            uv_template + np.random.randn(h, w, 2) * 0.1 for _ in range(n_images)
        ]

        textures = batch_unwrap(images, uv_coords_list, output_size=(32, 32))

        assert len(textures) == n_images
        for tex in textures:
            assert tex.shape == (32, 32, 3)
