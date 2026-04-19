"""
Lynx Pipeline — Hybrid Global (Original) + Local (UV Space) Matching.

Architecture:
  - **Global matching in original image space**: MiewID / MegaDescriptor
    embeddings on the (optionally enhanced) original image → cosine similarity.
  - **Local feature matching in UV space**: Fauna3D extracts canonical UV
    texture maps, then DISK + LightGlue match keypoints in UV coordinates
    where geometry is normalized (no perspective distortion, same anatomical
    region maps to same UV coordinate across poses).

The UV-space local matching is the key differentiator: spot patterns that
appear at wildly different pixel locations across poses are mapped to
consistent UV coordinates, making local feature matching far more reliable.

Fusion: calibrated weighted combination of global sim + UV local sim.
"""
import logging
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image

from .config import PipelineConfig

logger = logging.getLogger(__name__)


# ── UV texture extraction via Fauna3D ─────────────────────────────────────────

def extract_uv_texture(
    image_path: str,
    mask: np.ndarray | None,
    fauna_wrapper,
    texture_size: int = 512,
) -> np.ndarray | None:
    """Extract canonical UV texture map from a single image via Fauna3D.

    Fauna's netInstance returns a CoordMLP (texture network), not a rendered
    texture.  To produce an actual UV texture image we call Fauna's render_uv()
    which rasterises the mesh in UV space and queries the MLP at each texel.

    Args:
        image_path: path to the input image.
        mask: foreground mask (applied before Fauna inference).
        fauna_wrapper: FaunaStructure instance (from structure.py).
        texture_size: output UV texture resolution.

    Returns:
        (texture_size, texture_size, 3) uint8 UV texture, or None on failure.
    """
    try:
        import nvdiffrast.torch as dr
        from model.render.render import render_uv

        model = fauna_wrapper.model
        img = Image.open(image_path).convert("RGB")

        if mask is not None:
            arr = np.array(img)
            arr = arr * np.stack([mask] * 3, axis=-1)
            img = Image.fromarray(arr)

        tensor = T.ToTensor()(img)
        tensor = F.interpolate(
            tensor.unsqueeze(0), size=(256, 256),
            mode="bilinear", align_corners=False,
        )
        tensor = tensor.unsqueeze(1).to(device=fauna_wrapper.device)

        # Run Fauna inference (requires ~16 GiB VRAM — needs L40S/A100+)
        prior_shape, dino_pred, bank_embedding = model.netBase(
            total_iter=fauna_wrapper._total_iter,
            is_training=False,
            batch=[tensor],
            bank_enc=model.netInstance.netEncoder,
        )

        (shape, pose_raw, pose, mvp, w2c, campos,
         texture_mlp, im_features, deform, all_arti_params,
         light, forward_aux) = model.netInstance(
            tensor, prior_shape, fauna_wrapper._epoch,
            fauna_wrapper._total_iter, is_training=False,
        )

        # texture_mlp is a CoordMLP, not an image — use render_uv() to sample it
        if texture_mlp is None or shape is None:
            logger.debug("texture_mlp or shape is None")
            return None

        # Ensure the model has a rasterize context
        if model.glctx is None:
            model.glctx = dr.RasterizeGLContext()

        # render_uv rasterises the mesh in UV space and queries the MLP
        # Returns: (mask, kd, ks, normal)  where kd is (1, H, W, 3) diffuse color
        uv_mask, kd, ks, normal = render_uv(
            model.glctx,
            shape,
            [texture_size, texture_size],
            texture_mlp,
            feat=im_features,
        )

        # kd is the diffuse albedo (1, H, W, 3) in [0, 1] — this is our UV texture
        uv_tex = kd[0]  # (H, W, 3)
        uv_np = (uv_tex.detach().cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        uv_np = cv2.cvtColor(uv_np, cv2.COLOR_RGB2BGR)
        return uv_np

    except Exception as e:
        logger.warning("UV texture extraction failed for %s: %s", image_path, e)
        return None


def extract_uv_textures_batch(
    image_paths: list[str],
    masks: list[np.ndarray],
    fauna_wrapper,
    cfg: PipelineConfig,
    cache_dir: Path | None = None,
) -> list[np.ndarray | None]:
    """Extract UV textures for a batch of images.

    Args:
        image_paths: input image paths.
        masks: foreground masks.
        fauna_wrapper: FaunaStructure instance.
        cfg: pipeline config.
        cache_dir: optional cache directory for UV textures.

    Returns:
        List of UV texture arrays (or None for failed extractions).
    """
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)

    uv_textures = []
    n_success = 0
    tex_size = getattr(cfg, "uv_texture_size", 512)

    for i, (path, mask) in enumerate(zip(image_paths, masks)):
        stem = Path(path).stem

        # Check cache
        if cache_dir is not None:
            cached = cache_dir / f"{stem}_uv.npy"
            if cached.exists():
                uv_textures.append(np.load(cached))
                n_success += 1
                continue

        uv = extract_uv_texture(path, mask, fauna_wrapper, texture_size=tex_size)
        uv_textures.append(uv)

        if uv is not None:
            n_success += 1
            if cache_dir is not None:
                np.save(cache_dir / f"{stem}_uv.npy", uv)

        if (i + 1) % 50 == 0 or i == 0:
            logger.info("  UV textures: %d / %d (success: %d)", i + 1, len(image_paths), n_success)

        # Periodic GPU cleanup to prevent fragmentation / OOM
        if (i + 1) % 20 == 0:
            torch.cuda.empty_cache()

    logger.info(
        "UV texture extraction: %d / %d successful (%.1f%%)",
        n_success, len(image_paths), 100 * n_success / max(len(image_paths), 1),
    )
    return uv_textures


# ── Local feature matching in UV space ────────────────────────────────────────

def extract_uv_keypoints(
    uv_texture: np.ndarray,
    max_keypoints: int = 2048,
    device: str = "cuda",
) -> dict | None:
    """Extract DISK keypoints from a UV texture map.

    Args:
        uv_texture: (H, W, 3) uint8 BGR UV texture.
        max_keypoints: maximum keypoints to detect.
        device: 'cuda' or 'cpu'.

    Returns:
        dict with 'keypoints' (K, 2), 'descriptors' (K, D), 'scores' (K,)
        or None if too few keypoints found.
    """
    from kornia.feature import DISK as DISKDetector

    # Convert BGR → grayscale tensor
    gray = cv2.cvtColor(uv_texture, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # Pad to multiple of 16 for DISK's U-Net
    pad_h = (16 - h % 16) % 16
    pad_w = (16 - w % 16) % 16
    if pad_h > 0 or pad_w > 0:
        gray = cv2.copyMakeBorder(gray, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)

    tensor = torch.from_numpy(gray).float().unsqueeze(0).unsqueeze(0) / 255.0
    # DISK expects 3-channel input
    tensor = tensor.expand(-1, 3, -1, -1).to(device)

    disk = DISKDetector.from_pretrained("depth").to(device)
    with torch.no_grad():
        features = disk(tensor, n=max_keypoints, pad_if_not_divisible=True)

    if len(features) == 0 or features[0].keypoints.shape[0] < 3:
        return None

    feat = features[0]
    kp = feat.keypoints.cpu().numpy()
    desc = feat.descriptors.cpu().numpy()
    scores = feat.detection_scores.cpu().numpy() if hasattr(feat, "detection_scores") else np.ones(len(kp))

    # Filter keypoints inside original image bounds (not padding)
    valid = (kp[:, 0] < w) & (kp[:, 1] < h)
    if valid.sum() < 3:
        return None

    return {
        "keypoints": kp[valid],
        "descriptors": desc[valid],
        "scores": scores[valid],
    }


def match_uv_keypoints(
    kp_data_i: dict,
    kp_data_j: dict,
    lg_model,
    device: str = "cuda",
) -> float:
    """Match keypoints between two UV textures using a pre-loaded LightGlue.

    Args:
        kp_data_i: keypoint data for image i.
        kp_data_j: keypoint data for image j.
        lg_model: pre-loaded LightGlue model instance.
        device: 'cuda' or 'cpu'.

    Returns:
        Similarity score based on number of inlier matches.
    """
    kp_i = torch.from_numpy(kp_data_i["keypoints"]).float().unsqueeze(0).to(device)
    desc_i = torch.from_numpy(kp_data_i["descriptors"]).float().unsqueeze(0).to(device)
    kp_j = torch.from_numpy(kp_data_j["keypoints"]).float().unsqueeze(0).to(device)
    desc_j = torch.from_numpy(kp_data_j["descriptors"]).float().unsqueeze(0).to(device)

    h, w = 512, 512  # UV texture size
    data = {
        "image0": {
            "keypoints": kp_i,
            "descriptors": desc_i,
            "image_size": torch.tensor([[w, h]], device=device),  # kornia LightGlue expects [W, H]
        },
        "image1": {
            "keypoints": kp_j,
            "descriptors": desc_j,
            "image_size": torch.tensor([[w, h]], device=device),  # kornia LightGlue expects [W, H]
        },
    }

    with torch.no_grad():
        result = lg_model(data)

    matches = result["matches0"][0].cpu().numpy()
    n_matches = (matches >= 0).sum()

    # Normalize: similarity ∝ matches / sqrt(K_i * K_j)
    n_i = len(kp_data_i["keypoints"])
    n_j = len(kp_data_j["keypoints"])
    denom = max(np.sqrt(n_i * n_j), 1.0)
    return float(n_matches / denom)


def compute_uv_local_similarity(
    uv_textures: list[np.ndarray | None],
    candidate_pairs: list[tuple[int, int]],
    cfg: PipelineConfig,
    cache_path: Path | None = None,
) -> np.ndarray:
    """Compute pairwise UV-space local feature similarity.

    Only computes similarity for candidate_pairs (pre-filtered by global sim).
    Pairs where either UV texture is None get similarity 0.

    Args:
        uv_textures: list of UV texture arrays (None for failed extractions).
        candidate_pairs: list of (i, j) pairs to compare.
        cfg: pipeline config.
        cache_path: optional cache for the similarity matrix.

    Returns:
        (N, N) sparse similarity matrix.
    """
    if cache_path is not None and Path(cache_path).exists():
        logger.info("Loading cached UV-local similarity from %s", cache_path)
        return np.load(cache_path)

    n = len(uv_textures)
    sim = np.zeros((n, n), dtype=np.float32)
    np.fill_diagonal(sim, 1.0)

    device = cfg.device
    max_kp = cfg.disk_max_keypoints
    threshold = cfg.lightglue_match_threshold

    # Pre-extract keypoints for all valid UV textures
    logger.info("Extracting DISK keypoints from %d UV textures...", n)
    kp_cache = {}
    n_valid = 0
    for i, uv in enumerate(uv_textures):
        if uv is None:
            continue
        kp = extract_uv_keypoints(uv, max_keypoints=max_kp, device=device)
        if kp is not None:
            kp_cache[i] = kp
            n_valid += 1

    logger.info("Valid UV keypoints: %d / %d images", n_valid, n)

    # Instantiate LightGlue once and reuse for all pairs
    from kornia.feature import LightGlue
    lg_model = LightGlue("disk", filter_threshold=threshold).eval().to(device)

    # Match candidate pairs
    n_matched = 0
    for idx, (i, j) in enumerate(candidate_pairs):
        if i not in kp_cache or j not in kp_cache:
            continue

        score = match_uv_keypoints(kp_cache[i], kp_cache[j], lg_model, device)
        sim[i, j] = score
        sim[j, i] = score
        n_matched += 1

        if (idx + 1) % 1000 == 0:
            logger.info("  UV matching: %d / %d pairs (matched: %d)",
                        idx + 1, len(candidate_pairs), n_matched)

    logger.info(
        "UV-local similarity: %d pairs matched out of %d candidates",
        n_matched, len(candidate_pairs),
    )

    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, sim)
        logger.info("Saved UV-local similarity to %s", cache_path)

    return sim


# ── Hybrid fusion ─────────────────────────────────────────────────────────────

def fuse_global_uv_local(
    sim_global: np.ndarray,
    sim_uv_local: np.ndarray,
    sim_struct: np.ndarray | None = None,
    w_global: float = 0.5,
    w_uv_local: float = 0.3,
    w_struct: float = 0.2,
) -> np.ndarray:
    """Fuse global (original-space) + UV-local + optional structural similarity.

    Sparse-aware: for pairs without UV matches, fall back to global + struct.

    Args:
        sim_global: (N, N) global embedding similarity (original image space).
        sim_uv_local: (N, N) UV-space local feature similarity (sparse).
        sim_struct: (N, N) structural similarity (optional).
        w_global: weight for global similarity.
        w_uv_local: weight for UV-local similarity.
        w_struct: weight for structural similarity.

    Returns:
        (N, N) fused similarity matrix.
    """
    has_uv = sim_uv_local > 0
    np.fill_diagonal(has_uv, False)

    if sim_struct is None:
        sim_struct = np.zeros_like(sim_global)
        w_struct = 0.0

    # Full fusion for pairs with UV matches
    w_total_full = w_global + w_uv_local + w_struct
    fused_full = (
        w_global * sim_global
        + w_uv_local * sim_uv_local
        + w_struct * sim_struct
    ) / max(w_total_full, 1e-8)

    # Partial fusion for pairs without UV matches
    w_total_partial = w_global + w_struct
    if w_total_partial > 0:
        fused_partial = (w_global * sim_global + w_struct * sim_struct) / w_total_partial
    else:
        fused_partial = sim_global

    fused = np.where(has_uv, fused_full, fused_partial)
    np.fill_diagonal(fused, 1.0)

    uv_coverage = has_uv.sum() / max(has_uv.size - len(has_uv), 1)
    logger.info(
        "Hybrid fusion (w_global=%.2f, w_uv=%.2f, w_struct=%.2f, uv_coverage=%.1f%%)",
        w_global, w_uv_local, w_struct, uv_coverage * 100,
    )
    return fused.astype(np.float32)
