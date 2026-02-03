"""Environment verification tests.

These tests verify that all required dependencies are available
before running the main experiment code.
"""

import pytest


class TestCoreEnvironment:
    """Tests for core Python environment."""

    def test_torch_available(self):
        """PyTorch must be available."""
        import torch

        assert torch is not None

    def test_numpy_available(self):
        """NumPy must be available."""
        import numpy as np

        assert np is not None

    def test_pil_available(self):
        """Pillow must be available for image loading."""
        from PIL import Image

        assert Image is not None


@pytest.mark.skipif(
    not pytest.importorskip("torch").cuda.is_available(),
    reason="CUDA not available",
)
class TestCUDAEnvironment:
    """Tests for CUDA environment."""

    def test_cuda_available(self):
        """CUDA must be available for Fauna inference."""
        import torch

        assert torch.cuda.is_available(), "CUDA is required for Fauna inference"

    def test_cuda_device_count(self):
        """At least one CUDA device must be present."""
        import torch

        assert torch.cuda.device_count() > 0

    def test_nvdiffrast_import(self):
        """nvdiffrast required for differentiable rendering."""
        try:
            import nvdiffrast.torch as dr

            ctx = dr.RasterizeCudaContext()
            assert ctx is not None
        except ImportError:
            pytest.skip("nvdiffrast not installed (install from source)")

    def test_nvdiffrast_rasterize(self):
        """Basic nvdiffrast rasterization must work."""
        try:
            import nvdiffrast.torch as dr
        except ImportError:
            pytest.skip("nvdiffrast not installed (install from source)")

        import torch

        ctx = dr.RasterizeCudaContext()

        # Simple triangle
        vertices = torch.tensor(
            [
                [-0.5, -0.5, 0.0, 1.0],
                [0.5, -0.5, 0.0, 1.0],
                [0.0, 0.5, 0.0, 1.0],
            ],
            dtype=torch.float32,
            device="cuda",
        ).unsqueeze(0)

        faces = torch.tensor([[0, 1, 2]], dtype=torch.int32, device="cuda")

        rast, _ = dr.rasterize(ctx, vertices, faces, resolution=(64, 64))

        assert rast.shape == (1, 64, 64, 4)
        assert (rast[..., -1] > 0).any()  # Some pixels should be covered


class TestOptionalDependencies:
    """Tests for optional but recommended dependencies."""

    def test_opencv_available(self):
        """OpenCV recommended for image quality metrics."""
        try:
            import cv2

            assert cv2 is not None
        except ImportError:
            pytest.skip("OpenCV not available (optional)")

    def test_pytorch3d_available(self):
        """pytorch3d used for mesh operations."""
        try:
            from pytorch3d.structures import Meshes

            assert Meshes is not None
        except ImportError:
            pytest.skip("pytorch3d not available (optional)")

    def test_scipy_available(self):
        """SciPy used for various computations."""
        import scipy

        assert scipy is not None


class TestPackageImports:
    """Tests that package modules can be imported."""

    def test_import_main_package(self):
        """Main package should import."""
        import lynx_stitching

        assert lynx_stitching.__version__ is not None

    def test_import_data_module(self):
        """Data module should import."""
        from lynx_stitching.data import prepare_image_for_fauna

        assert prepare_image_for_fauna is not None

    def test_import_stitching_module(self):
        """Stitching module should import."""
        from lynx_stitching.stitching import weighted_blend, compute_quality_weights

        assert weighted_blend is not None
        assert compute_quality_weights is not None
