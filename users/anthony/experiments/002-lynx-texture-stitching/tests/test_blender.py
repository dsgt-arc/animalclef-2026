"""Tests for texture blending."""

import torch


class TestWeightedBlend:
    """Tests for weighted average blending."""

    def test_weighted_blend_single(self):
        """Single texture should return itself."""
        from lynx_stitching.stitching.blender import weighted_blend

        texture = torch.rand(1, 64, 64, 3)
        weight = torch.ones(1, 64, 64)

        blended, total = weighted_blend([texture], [weight])

        assert torch.allclose(blended, texture, atol=1e-6)

    def test_weighted_blend_equal_weights(self):
        """Equal weights should give average."""
        from lynx_stitching.stitching.blender import weighted_blend

        tex1 = torch.ones(1, 64, 64, 3) * 0.0
        tex2 = torch.ones(1, 64, 64, 3) * 1.0
        w1 = torch.ones(1, 64, 64)
        w2 = torch.ones(1, 64, 64)

        blended, _ = weighted_blend([tex1, tex2], [w1, w2])

        # Should be average: 0.5
        assert torch.allclose(blended, torch.ones_like(blended) * 0.5)

    def test_weighted_blend_respects_weights(self):
        """Blend should respect weight ratios."""
        from lynx_stitching.stitching.blender import weighted_blend

        tex1 = torch.ones(1, 64, 64, 3) * 0.0
        tex2 = torch.ones(1, 64, 64, 3) * 1.0
        w1 = torch.ones(1, 64, 64) * 1.0
        w2 = torch.ones(1, 64, 64) * 3.0

        blended, _ = weighted_blend([tex1, tex2], [w1, w2])

        # Should be weighted average: (0*1 + 1*3) / 4 = 0.75
        assert torch.allclose(blended, torch.ones_like(blended) * 0.75)

    def test_weighted_blend_total_weight(self):
        """total_weight should be sum of weights."""
        from lynx_stitching.stitching.blender import weighted_blend

        tex1 = torch.rand(1, 64, 64, 3)
        tex2 = torch.rand(1, 64, 64, 3)
        w1 = torch.ones(1, 64, 64) * 2.0
        w2 = torch.ones(1, 64, 64) * 3.0

        _, total = weighted_blend([tex1, tex2], [w1, w2])

        assert torch.allclose(total, torch.ones_like(total) * 5.0)

    def test_weighted_blend_handles_zero_weight(self):
        """Pixels with zero weight should not NaN."""
        from lynx_stitching.stitching.blender import weighted_blend

        tex1 = torch.ones(1, 64, 64, 3)
        w1 = torch.zeros(1, 64, 64)

        blended, _ = weighted_blend([tex1], [w1])

        assert not torch.isnan(blended).any()


class TestFillMissing:
    """Tests for filling missing regions."""

    def test_fill_missing_with_fallback(self):
        """Missing regions should be filled with fallback."""
        from lynx_stitching.stitching.blender import fill_missing_regions

        texture = torch.zeros(1, 64, 64, 3)
        coverage = torch.zeros(1, 64, 64)
        coverage[:, :32, :] = 1.0  # Left half covered

        uv_mask = torch.ones(1, 64, 64, 1)

        fallback = torch.ones(1, 64, 64, 3) * 0.5

        filled = fill_missing_regions(
            texture, coverage, uv_mask, fallback_texture=fallback, inpaint=False
        )

        # Left half should be zeros (covered)
        assert torch.allclose(filled[:, :32, :, :], torch.zeros(1, 32, 64, 3))
        # Right half should be filled with fallback
        assert torch.allclose(filled[:, 32:, :, :], torch.ones(1, 32, 64, 3) * 0.5)

    def test_fill_missing_respects_uv_mask(self):
        """Fill should only affect valid UV pixels."""
        from lynx_stitching.stitching.blender import fill_missing_regions

        texture = torch.zeros(1, 64, 64, 3)
        coverage = torch.zeros(1, 64, 64)
        uv_mask = torch.zeros(1, 64, 64, 1)  # No valid UV pixels

        fallback = torch.ones(1, 64, 64, 3)

        filled = fill_missing_regions(
            texture, coverage, uv_mask, fallback_texture=fallback, inpaint=False
        )

        # Nothing should be filled since no valid UV pixels
        assert torch.allclose(filled, texture)


class TestBlendConsistency:
    """Tests for blend consistency computation."""

    def test_blend_consistency_identical(self):
        """Identical textures should have zero consistency std."""
        from lynx_stitching.stitching.blender import compute_blend_consistency

        tex = torch.ones(1, 64, 64, 3) * 0.5
        vis = torch.ones(1, 64, 64, 1)

        std = compute_blend_consistency([tex, tex, tex], [vis, vis, vis])

        assert torch.allclose(std, torch.zeros_like(std), atol=1e-6)

    def test_blend_consistency_different(self):
        """Different textures should have non-zero std."""
        from lynx_stitching.stitching.blender import compute_blend_consistency

        tex1 = torch.ones(1, 64, 64, 3) * 0.0
        tex2 = torch.ones(1, 64, 64, 3) * 1.0
        vis = torch.ones(1, 64, 64, 1)

        std = compute_blend_consistency([tex1, tex2], [vis, vis])

        assert std.mean() > 0

    def test_blend_consistency_single_view(self):
        """Single view should return zeros."""
        from lynx_stitching.stitching.blender import compute_blend_consistency

        tex = torch.rand(1, 64, 64, 3)
        vis = torch.ones(1, 64, 64, 1)

        std = compute_blend_consistency([tex], [vis])

        assert torch.allclose(std, torch.zeros_like(std))
