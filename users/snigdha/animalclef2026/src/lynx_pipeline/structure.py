"""
Lynx Pipeline — Step 5: Structural Similarity via Fauna3D Canonical Meshes.

Uses 3D-Fauna (CVPR 2024) to reconstruct a canonical 3D mesh from each image.
Because the canonical mesh is pose-invariant, comparing mesh vertex positions
directly gives structural similarity that is immune to pose/viewpoint changes.

For each image, Fauna outputs:
  - shape.v_pos: deformed mesh vertices  (instance-specific shape)
  - prior_shape.v_pos: canonical base mesh (shared across species bank)
  - deform: per-vertex deformation from prior → instance
  - class_vector: SBSM bank embedding (species-adaptive)

We use the deformation field + class vector as the structural descriptor:
  - Deformation encodes instance-specific shape (body proportions, ear shape, etc.)
  - Class vector encodes the species bank attention weights (structural category)

Fallback: if Fauna is not installed (no nvdiffrast), falls back to DINOv2
mean-pooled patch tokens.
"""
import logging
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

from .config import PipelineConfig

logger = logging.getLogger(__name__)


def _fauna_available() -> bool:
    """Check if Fauna3D dependencies are installed."""
    try:
        import nvdiffrast  # noqa: F401
        return True
    except ImportError:
        return False


@contextmanager
def _working_directory(path: Path):
    """Temporarily change working directory."""
    old_cwd = os.getcwd()
    try:
        os.chdir(path)
        yield
    finally:
        os.chdir(old_cwd)


def _get_fauna_root() -> Path:
    """Find vendor/3DAnimals relative to this repo."""
    # Walk up from src/lynx_pipeline/structure.py to find the repo root
    # structure.py -> lynx_pipeline -> src -> animalclef2026 -> snigdha -> users -> animalclef-2026
    p = Path(__file__).resolve()
    for parent in p.parents:
        candidate = parent / "vendor" / "3DAnimals"
        if candidate.is_dir() and (candidate / "model").is_dir():
            return candidate
    raise FileNotFoundError("Cannot find vendor/3DAnimals in any parent directory")


class FaunaStructure:
    """Fauna3D wrapper for structural feature extraction."""

    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg
        self.device = cfg.device
        self._model = None
        self._fauna_root = _get_fauna_root()

        # Add Fauna to sys.path
        fauna_str = str(self._fauna_root)
        if fauna_str not in sys.path:
            sys.path.insert(0, fauna_str)

    def _load_model(self):
        """Load Fauna model with Hydra config."""
        from hydra import compose, initialize_config_dir
        from hydra.core.global_hydra import GlobalHydra

        from model import build_model
        from model.utils.misc import setup_runtime

        config_dir = self._fauna_root / "config"
        checkpoint = self._fauna_root / "results" / "fauna" / "pretrained_fauna" / "pretrained_fauna.pth"

        if not checkpoint.exists():
            raise FileNotFoundError(f"Fauna checkpoint not found at {checkpoint}. Run setup_fauna.sbatch first.")

        GlobalHydra.instance().clear()
        with initialize_config_dir(config_dir=str(config_dir), version_base=None):
            hydra_cfg = compose(config_name="test_fauna")

        self.device = setup_runtime(hydra_cfg)

        with _working_directory(self._fauna_root):
            self._model = build_model(hydra_cfg.model)

        cp = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self._model.load_model_state(cp)
        self._model.to(self.device)
        self._model.set_eval()
        self._epoch = cp.get("epoch", 999)
        self._total_iter = cp.get("total_iter", 999999)

    @property
    def model(self):
        if self._model is None:
            self._load_model()
        return self._model

    @torch.no_grad()
    def extract_features(self, image_path: str, mask: np.ndarray | None = None) -> dict:
        """Run Fauna inference and extract structural features.

        Returns dict with:
          - deform: (V, 3) vertex deformation from canonical
          - class_vector: (D,) SBSM bank embedding
          - v_pos: (V, 3) instance mesh vertices
        """
        model = self.model

        img = Image.open(image_path).convert("RGB")
        if mask is not None:
            arr = np.array(img)
            arr = arr * np.stack([mask] * 3, axis=-1)
            img = Image.fromarray(arr)

        tensor = T.ToTensor()(img)
        tensor = torch.nn.functional.interpolate(
            tensor.unsqueeze(0), size=(256, 256),
            mode="bilinear", align_corners=False,
        )
        tensor = tensor.unsqueeze(1).to(device=self.device)  # [1, 1, 3, 256, 256]

        # Base network → canonical shape + bank embedding
        prior_shape, dino_pred, bank_embedding = model.netBase(
            total_iter=self._total_iter,
            is_training=False,
            batch=[tensor],
            bank_enc=model.netInstance.netEncoder,
        )

        # Instance network → deformed shape + pose
        (shape, pose_raw, pose, mvp, w2c, campos,
         texture_pred, im_features, deform, all_arti_params,
         light, forward_aux) = model.netInstance(
            tensor, prior_shape, self._epoch, self._total_iter, is_training=False
        )

        return {
            "deform": deform[0].cpu().float().numpy(),       # (V, 3)
            "class_vector": bank_embedding[0].cpu().float().numpy(),  # (D,)
            "v_pos": shape.v_pos[0].cpu().float().numpy() if hasattr(shape.v_pos, '__len__') and shape.v_pos.dim() > 2 else shape.v_pos.cpu().float().numpy(),  # (V, 3)
        }


def extract_fauna_features(
    image_paths: list[str],
    masks: list[np.ndarray],
    cfg: PipelineConfig,
    cache_path: Path | None = None,
) -> np.ndarray:
    """Extract Fauna3D structural descriptors for all images.

    For each image, concatenates:
      - Flattened deformation field (V*3 dims) — instance shape
      - Class vector (D dims) — species bank embedding

    Returns (N, F) array of L2-normalised structural descriptors.
    """
    if cache_path is not None and Path(cache_path).exists():
        logger.info("Loading cached Fauna features from %s", cache_path)
        return np.load(cache_path)

    fauna = FaunaStructure(cfg)
    descriptors = []
    class_dim = None

    for i, (path, mask) in enumerate(zip(image_paths, masks)):
        try:
            feats = fauna.extract_features(path, mask)
            # Use only class_vector (SBSM bank embedding) — fixed dimensionality
            # The deformation field has variable vertex count per image
            desc = feats["class_vector"].copy()

            if class_dim is None:
                class_dim = desc.shape[0]
                logger.info("Fauna class_vector dim: %d", class_dim)
        except Exception as e:
            logger.warning("Fauna failed on image %d (%s): %s", i, Path(path).name, e)
            if class_dim is not None:
                desc = np.zeros(class_dim)
            else:
                desc = np.zeros(1)  # placeholder
            descriptors.append(desc)
            continue

        # L2 normalise
        norm = np.linalg.norm(desc)
        if norm > 1e-8:
            desc = desc / norm
        descriptors.append(desc)

        if (i + 1) % 50 == 0 or i == 0:
            logger.info("  Fauna features: %d / %d", i + 1, len(image_paths))

        # Free GPU memory periodically
        if (i + 1) % 200 == 0:
            torch.cuda.empty_cache()

    result = np.stack(descriptors).astype(np.float32)

    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        try:
            np.save(cache_path, result)
            logger.info("Saved Fauna features to %s", cache_path)
        except OSError:
            logger.warning("Could not save Fauna feature cache")

    logger.info("Extracted Fauna features for %d images (%d dims)", len(result), result.shape[1])
    return result


# ── DINOv2 fallback ──────────────────────────────────────────────────────────

_DINOV2_MEAN = (0.485, 0.456, 0.406)
_DINOV2_STD = (0.229, 0.224, 0.225)


def _load_dinov2(cfg: PipelineConfig):
    model = torch.hub.load(
        "facebookresearch/dinov2",
        cfg.dinov2_model_name,
        pretrained=True,
    )
    model.eval().to(cfg.device)
    return model


def _make_transform(size: int):
    return T.Compose([
        T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=_DINOV2_MEAN, std=_DINOV2_STD),
    ])


def _apply_mask_to_image(img: Image.Image, mask: np.ndarray) -> Image.Image:
    arr = np.array(img)
    mask_3c = np.stack([mask] * 3, axis=-1)
    arr = arr * mask_3c
    return Image.fromarray(arr)


def extract_patch_tokens_pooled(
    image_paths: list[str],
    masks: list[np.ndarray],
    cfg: PipelineConfig,
    cache_path: Path | None = None,
) -> np.ndarray:
    """DINOv2 mean-pooled patch tokens fallback. Returns (N, D) array."""
    if cache_path is not None and Path(cache_path).exists():
        logger.info("Loading cached pooled patch tokens from %s", cache_path)
        return np.load(cache_path)

    model = _load_dinov2(cfg)
    tfm = _make_transform(cfg.dinov2_input_size)

    pooled_list = []
    for i in range(0, len(image_paths), cfg.batch_size):
        batch_paths = image_paths[i : i + cfg.batch_size]
        batch_masks = masks[i : i + cfg.batch_size]
        tensors = []
        for p, m in zip(batch_paths, batch_masks):
            img = Image.open(p).convert("RGB")
            img_masked = _apply_mask_to_image(img, m)
            tensors.append(tfm(img_masked))

        x = torch.stack(tensors).to(cfg.device)
        with torch.no_grad():
            features = model.get_intermediate_layers(x, n=1, reshape=False)
            patch_tokens = features[0]

        for b in range(patch_tokens.shape[0]):
            tok = patch_tokens[b].cpu().float().numpy()
            m_vec = tok.mean(axis=0)
            m_vec = m_vec / (np.linalg.norm(m_vec) + 1e-8)
            pooled_list.append(m_vec)

        if (i + cfg.batch_size) % (cfg.batch_size * 10) == 0:
            logger.info("  Patch tokens: %d / %d",
                        min(i + cfg.batch_size, len(image_paths)), len(image_paths))

    pooled = np.stack(pooled_list).astype(np.float32)

    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        try:
            np.save(cache_path, pooled)
            logger.info("Saved pooled patch tokens to %s", cache_path)
        except OSError:
            logger.warning("Could not save pooled patch token cache")

    logger.info("Extracted pooled patch tokens for %d images", len(pooled_list))
    return pooled


# ── Similarity computation ────────────────────────────────────────────────────

def compute_structure_similarity_matrix(
    features: np.ndarray,
    cfg: PipelineConfig,
) -> np.ndarray:
    """Compute N×N cosine similarity from structural feature vectors.

    Args:
        features: (N, D) array of L2-normalised feature vectors
                  (either Fauna descriptors or DINOv2 pooled tokens).

    Returns:
        (N, N) cosine similarity matrix.
    """
    n = features.shape[0]
    logger.info("Computing structure similarity (%d × %d)", n, n)

    sim = (features @ features.T).astype(np.float32)
    np.fill_diagonal(sim, 1.0)

    logger.info("Structure similarity matrix computed")
    return sim
