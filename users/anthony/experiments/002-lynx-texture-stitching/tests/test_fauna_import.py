"""Tests for Fauna model loading and inference."""

import sys
from pathlib import Path

import pytest
import torch

# Paths
# tests/test_fauna_import.py -> 002-lynx-texture-stitching -> experiments -> anthony -> users -> animalclef-2026
REPO_ROOT = Path(__file__).parents[5]
FAUNA_ROOT = REPO_ROOT / "vendor" / "3DAnimals"
CHECKPOINT_PATH = (
    FAUNA_ROOT / "results" / "fauna" / "pretrained_fauna" / "pretrained_fauna.pth"
)
DATA_ROOT = Path.home() / "scratch" / "animalclef-2026" / "data" / "czechlynx"
TEST_SUBSET = Path(__file__).parent.parent / "data" / "test_subset.csv"


@pytest.fixture(scope="class")
def fauna_path():
    """Ensure Fauna is on Python path."""
    if str(FAUNA_ROOT) not in sys.path:
        sys.path.insert(0, str(FAUNA_ROOT))
    return FAUNA_ROOT


def _check_nvdiffrast():
    """Check if nvdiffrast is available."""
    try:
        import importlib.util

        return importlib.util.find_spec("nvdiffrast") is not None
    except ImportError:
        return False


def _check_cuda():
    """Check if CUDA is available."""
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


def _check_checkpoint():
    """Check if Fauna checkpoint exists."""
    return CHECKPOINT_PATH.exists()


# Condition for full Fauna tests
FAUNA_READY = _check_nvdiffrast() and _check_cuda() and _check_checkpoint()
FAUNA_SKIP_REASON = (
    "nvdiffrast not installed"
    if not _check_nvdiffrast()
    else "CUDA not available"
    if not _check_cuda()
    else f"Checkpoint not found at {CHECKPOINT_PATH}"
)


class TestFaunaImports:
    """Tests for Fauna module imports."""

    def test_fauna_root_exists(self, fauna_path):
        """Fauna vendor directory must exist."""
        assert fauna_path.exists(), f"Fauna not found at {fauna_path}"

    @pytest.mark.skipif(not _check_nvdiffrast(), reason="nvdiffrast not installed")
    def test_import_model_module(self, fauna_path):
        """Fauna model module should import."""
        from model import build_model

        assert build_model is not None

    @pytest.mark.skipif(not _check_nvdiffrast(), reason="nvdiffrast not installed")
    def test_import_render_module(self, fauna_path):
        """Fauna render module should import."""
        from model.render import render

        assert hasattr(render, "render_uv")

    @pytest.mark.skipif(not _check_nvdiffrast(), reason="nvdiffrast not installed")
    def test_import_mesh_module(self, fauna_path):
        """Fauna mesh utilities should import."""
        from model.render.mesh import make_mesh

        assert make_mesh is not None

    @pytest.mark.skipif(not _check_nvdiffrast(), reason="nvdiffrast not installed")
    def test_import_skinning_module(self, fauna_path):
        """Fauna skinning module should import."""
        from model.geometry.skinning import estimate_bones, skinning

        assert estimate_bones is not None
        assert skinning is not None


@pytest.mark.skipif(not FAUNA_READY, reason=FAUNA_SKIP_REASON)
class TestFaunaModel:
    """Tests for Fauna model loading (requires CUDA + nvdiffrast + checkpoint)."""

    def test_fauna_inference_wrapper_init(self, fauna_path):
        """FaunaInference wrapper should initialize."""
        from lynx_stitching.inference import FaunaInference

        fauna = FaunaInference(
            checkpoint_path=CHECKPOINT_PATH,
            device="cuda",
        )
        assert fauna is not None
        assert fauna._model is None  # Should be lazy loaded

    def test_fauna_model_loads(self, fauna_path):
        """Fauna model should load from checkpoint."""
        import os

        from hydra import compose, initialize_config_dir
        from hydra.core.global_hydra import GlobalHydra
        from model import build_model
        from model.utils.misc import setup_runtime

        config_dir = FAUNA_ROOT / "config"
        if not config_dir.exists():
            pytest.skip("Fauna config not found")

        # Clear any existing Hydra instance and compose config
        GlobalHydra.instance().clear()
        with initialize_config_dir(config_dir=str(config_dir), version_base=None):
            cfg = compose(config_name="test_fauna")

        device = setup_runtime(cfg)

        # Build model from Fauna directory (required for loading tets data)
        old_cwd = os.getcwd()
        try:
            os.chdir(FAUNA_ROOT)
            model = build_model(cfg.model)
        finally:
            os.chdir(old_cwd)

        cp = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
        model.load_model_state(cp)
        model.to(device)

        assert model is not None

    def test_render_uv_function(self, fauna_path):
        """render_uv function should be accessible."""
        from model.render.render import render_uv

        assert render_uv is not None
        assert callable(render_uv)


@pytest.mark.skipif(not FAUNA_READY, reason=FAUNA_SKIP_REASON)
class TestFaunaInference:
    """End-to-end Fauna inference tests on real images."""

    @pytest.fixture(scope="class")
    def fauna_model(self, fauna_path):
        """Load Fauna model once for all tests in class."""
        from lynx_stitching.inference import FaunaInference

        fauna = FaunaInference(
            checkpoint_path=CHECKPOINT_PATH,
            config_path=FAUNA_ROOT / "config" / "test_fauna.yaml",
            device="cuda",
        )
        # Trigger model load
        _ = fauna.model
        return fauna

    @pytest.fixture
    def test_image_path(self):
        """Get a test image from CzechLynx."""
        if not DATA_ROOT.exists():
            pytest.skip(f"CzechLynx data not found at {DATA_ROOT}")

        # Use first image from test subset
        if TEST_SUBSET.exists():
            import csv

            with open(TEST_SUBSET) as f:
                reader = csv.DictReader(f)
                row = next(reader)
                img_path = DATA_ROOT / row["path"]
                if img_path.exists():
                    return img_path

        # Fallback: find any image
        images = list(DATA_ROOT.glob("CzechLynx/**/*.jpg"))
        if not images:
            pytest.skip("No test images found")
        return images[0]

    def test_load_and_preprocess_image(self, fauna_model, test_image_path):
        """Test image loading and preprocessing."""
        from PIL import Image

        # Load raw image
        img = Image.open(test_image_path)
        assert img is not None
        print(f"\nTest image: {test_image_path}")
        print(f"Original size: {img.size}")

        # Preprocess for Fauna
        tensor = fauna_model.load_image(test_image_path)

        assert tensor.shape[0] == 1  # batch
        assert tensor.shape[1] == 1  # frames
        assert tensor.shape[2] == 3  # RGB
        assert tensor.shape[3] == tensor.shape[4]  # square
        print(f"Preprocessed tensor shape: {tensor.shape}")

    def test_fauna_inference_single_image(self, fauna_model, test_image_path):
        """Run Fauna inference on a single image."""
        # Load image
        image = fauna_model.load_image(test_image_path)
        print(f"\nRunning inference on: {test_image_path.name}")

        # Run inference
        outputs = fauna_model.infer(image)

        # Check outputs
        assert "shape" in outputs
        assert "pose" in outputs
        assert "texture_pred" in outputs
        assert "mvp" in outputs

        # Check shape has vertices and faces
        shape = outputs["shape"]
        assert hasattr(shape, "v_pos")
        assert hasattr(shape, "t_pos_idx")

        print(f"Mesh vertices: {shape.v_pos.shape}")
        print(f"Mesh faces: {shape.t_pos_idx.shape}")
        print(f"Pose shape: {outputs['pose'].shape}")

    def test_fauna_render(self, fauna_model, test_image_path):
        """Test rendering the reconstructed mesh."""
        image = fauna_model.load_image(test_image_path)
        outputs = fauna_model.infer(image)

        # Render shaded view
        renders = fauna_model.render(
            outputs, render_modes=["shaded"], resolution=(256, 256)
        )

        assert "shaded" in renders
        shaded = renders["shaded"]

        # Should be [B, C, H, W] or [B, H, W, C]
        assert shaded.dim() == 4
        print(f"\nRendered shape: {shaded.shape}")

    def test_fauna_uv_texture(self, fauna_model, test_image_path):
        """Test UV texture extraction."""
        image = fauna_model.load_image(test_image_path)
        outputs = fauna_model.infer(image)

        # Check UV coordinates exist
        shape = outputs["shape"]
        if shape.v_tex is not None:
            print(f"\nUV coordinates shape: {shape.v_tex.shape}")
            assert shape.v_tex.shape[-1] == 2  # UV has 2 components

            # UV should be in [0, 1]
            assert shape.v_tex.min() >= 0
            assert shape.v_tex.max() <= 1
        else:
            pytest.skip("Model does not output UV coordinates")

    def test_fauna_save_outputs(self, fauna_model, test_image_path, tmp_path):
        """Test saving mesh and renders."""
        image = fauna_model.load_image(test_image_path)
        outputs = fauna_model.infer(image)

        # Save mesh
        mesh_path = tmp_path / "test_mesh.obj"
        fauna_model.save_mesh_obj(outputs["shape"], mesh_path)
        assert mesh_path.exists()
        print(f"\nSaved mesh to: {mesh_path}")

        # Save pose
        pose_path = tmp_path / "test_pose.txt"
        fauna_model.save_pose(outputs["pose"], pose_path)
        assert pose_path.exists()

        # Save render
        renders = fauna_model.render(outputs, render_modes=["shaded"])
        render_path = tmp_path / "test_render.png"
        fauna_model.save_render(renders["shaded"], render_path)
        assert render_path.exists()
        print(f"Saved render to: {render_path}")


@pytest.mark.skipif(not FAUNA_READY, reason=FAUNA_SKIP_REASON)
class TestFaunaBatchInference:
    """Test batch inference on multiple images."""

    @pytest.fixture(scope="class")
    def fauna_model(self, fauna_path):
        """Load Fauna model once."""
        from lynx_stitching.inference import FaunaInference

        fauna = FaunaInference(
            checkpoint_path=CHECKPOINT_PATH,
            config_path=FAUNA_ROOT / "config" / "test_fauna.yaml",
            device="cuda",
        )
        _ = fauna.model
        return fauna

    def test_inference_multiple_images_same_individual(self, fauna_model):
        """Run inference on multiple images of the same lynx."""
        if not TEST_SUBSET.exists():
            pytest.skip("Test subset not found")
        if not DATA_ROOT.exists():
            pytest.skip("CzechLynx data not found")

        import csv

        # Get 5 images from lynx_041
        image_paths = []
        with open(TEST_SUBSET) as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["identity"] == "lynx_041":
                    img_path = DATA_ROOT / row["path"]
                    if img_path.exists():
                        image_paths.append(img_path)
                    if len(image_paths) >= 5:
                        break

        if len(image_paths) < 3:
            pytest.skip("Not enough test images found")

        print(f"\nProcessing {len(image_paths)} images of lynx_041")

        results = []
        for path in image_paths:
            image = fauna_model.load_image(path)
            outputs = fauna_model.infer(image)
            results.append(outputs)
            print(f"  {path.name}: mesh verts={outputs['shape'].v_pos.shape[1]}")

        # Verify all images were processed and have valid outputs
        # Note: Fauna's DMTet generates different mesh topologies per image
        # due to adaptive resolution based on the predicted SDF values
        for i, r in enumerate(results):
            assert r["shape"].v_pos is not None
            assert r["prior_shape"].v_pos is not None
            assert r["pose"] is not None
            assert r["texture_pred"] is not None

        print(f"All {len(results)} images processed successfully")
        print(f"Mesh vertex counts: {[r['shape'].v_pos.shape[1] for r in results]}")
