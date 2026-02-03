"""Tests for visibility computation."""

import pytest
import torch


class TestFaceVisibility:
    """Tests for face visibility computation."""

    def test_compute_face_visibility_basic(self):
        """compute_face_visibility should work with basic input."""
        from lynx_stitching.stitching.visibility import compute_face_visibility

        # Face IDs: 0=background, 1-3 are visible faces
        face_ids = torch.tensor(
            [
                [[0, 1, 1], [2, 2, 0], [3, 0, 0]],
            ]
        )  # [1, 3, 3]

        visibility = compute_face_visibility(face_ids, num_faces=5)

        assert visibility.shape == (1, 5)
        # Faces 0, 1, 2 should be visible (0-indexed from face IDs 1, 2, 3)
        assert visibility[0, 0] == 1.0  # Face 0 (from face_id 1)
        assert visibility[0, 1] == 1.0  # Face 1 (from face_id 2)
        assert visibility[0, 2] == 1.0  # Face 2 (from face_id 3)
        assert visibility[0, 3] == 0.0  # Face 3 not visible
        assert visibility[0, 4] == 0.0  # Face 4 not visible

    def test_compute_face_visibility_all_background(self):
        """All background should give no visible faces."""
        from lynx_stitching.stitching.visibility import compute_face_visibility

        face_ids = torch.zeros(1, 10, 10)  # All background

        visibility = compute_face_visibility(face_ids, num_faces=5)

        assert visibility.sum() == 0

    def test_compute_face_visibility_batched(self):
        """compute_face_visibility should work with batched input."""
        from lynx_stitching.stitching.visibility import compute_face_visibility

        face_ids = torch.tensor(
            [
                [[1, 0], [0, 2]],
                [[3, 3], [0, 0]],
            ]
        )  # [2, 2, 2]

        visibility = compute_face_visibility(face_ids, num_faces=4)

        assert visibility.shape == (2, 4)
        # Batch 0: faces 0, 1 visible
        assert visibility[0, 0] == 1.0
        assert visibility[0, 1] == 1.0
        # Batch 1: face 2 visible
        assert visibility[1, 2] == 1.0


class TestAggregateVisibility:
    """Tests for visibility aggregation."""

    def test_aggregate_visibility_single(self):
        """aggregate_visibility with single input should return same."""
        from lynx_stitching.stitching.visibility import aggregate_visibility

        vis = torch.rand(1, 64, 64, 1)
        combined = aggregate_visibility([vis])

        assert torch.equal(combined, vis)

    def test_aggregate_visibility_multiple(self):
        """aggregate_visibility should take maximum across views."""
        from lynx_stitching.stitching.visibility import aggregate_visibility

        vis1 = torch.tensor([[[[1.0], [0.0]], [[0.0], [0.0]]]])
        vis2 = torch.tensor([[[[0.0], [1.0]], [[0.0], [0.0]]]])
        vis3 = torch.tensor([[[[0.0], [0.0]], [[1.0], [0.0]]]])

        combined = aggregate_visibility([vis1, vis2, vis3])

        expected = torch.tensor([[[[1.0], [1.0]], [[1.0], [0.0]]]])
        assert torch.equal(combined, expected)


class TestCoverage:
    """Tests for coverage computation."""

    def test_compute_coverage_full(self):
        """Full visibility should give 100% coverage."""
        from lynx_stitching.stitching.visibility import compute_coverage

        visibility = torch.ones(1, 64, 64, 1)
        uv_mask = torch.ones(1, 64, 64, 1)

        coverage = compute_coverage(visibility, uv_mask)

        assert coverage == pytest.approx(1.0)

    def test_compute_coverage_half(self):
        """Half visibility should give ~50% coverage."""
        from lynx_stitching.stitching.visibility import compute_coverage

        visibility = torch.zeros(1, 64, 64, 1)
        visibility[:, :32, :, :] = 1.0
        uv_mask = torch.ones(1, 64, 64, 1)

        coverage = compute_coverage(visibility, uv_mask)

        assert coverage == pytest.approx(0.5)

    def test_compute_coverage_respects_mask(self):
        """Coverage should only count valid UV pixels."""
        from lynx_stitching.stitching.visibility import compute_coverage

        visibility = torch.ones(1, 64, 64, 1)
        uv_mask = torch.zeros(1, 64, 64, 1)
        uv_mask[:, :32, :, :] = 1.0  # Only half is valid

        coverage = compute_coverage(visibility, uv_mask)

        # All valid pixels are visible
        assert coverage == pytest.approx(1.0)
