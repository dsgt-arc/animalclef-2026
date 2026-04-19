"""Lynx Pipeline — Step 4: Global Embeddings.

Supports multiple embedding models:
  - megadescriptor-l-384: MegaDescriptor-L-384 (animal re-ID, 1024-d)
  - miewid-msv3: MiewID v3 (animal re-ID, HuggingFace)
  - dinov2: DINOv2-large CLS token (generic features)
"""
import logging
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

from .config import PipelineConfig

# ── MSRCR nighttime enhancement ────────────────────────────────────────────
_MSRCR_BRIGHTNESS_THRESH = 80.0


def _msrcr_pil(img: Image.Image, sigmas: tuple = (15.0, 80.0, 250.0)) -> Image.Image:
    """Multi-Scale Retinex with Color Restoration.

    Lifts nighttime camera-trap images (mean brightness < 80/255) into the
    daytime training distribution of MiewID / MegaDescriptor without altering
    already-bright images.
    """
    import scipy.ndimage

    arr = np.asarray(img).astype(np.float32) / 255.0
    if arr.mean() * 255.0 >= _MSRCR_BRIGHTNESS_THRESH:
        return img  # daytime passthrough

    log_arr = np.log1p(arr * 255.0)
    retinex = np.zeros_like(log_arr)
    for sigma in sigmas:
        blurred = scipy.ndimage.gaussian_filter(arr, sigma=(sigma, sigma, 0))
        retinex += log_arr - np.log1p(blurred * 255.0 + 1e-6)
    retinex /= len(sigmas)

    total = arr.sum(axis=2, keepdims=True) * 255.0 + 1e-6
    color_ratio = np.log1p(arr * 255.0 / total)
    msrcr = color_ratio * retinex

    for c in range(3):
        ch = msrcr[..., c]
        ch_min, ch_max = ch.min(), ch.max()
        if ch_max > ch_min:
            msrcr[..., c] = (ch - ch_min) / (ch_max - ch_min)

    return Image.fromarray((np.clip(msrcr, 0.0, 1.0) * 255.0).astype(np.uint8))

logger = logging.getLogger(__name__)

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


# ── Model loaders ──────────────────────────────────────────────────────────

def _load_megadescriptor(cfg: PipelineConfig):
    import timm
    model = timm.create_model("hf-hub:BVRA/MegaDescriptor-L-384", pretrained=True, num_classes=0)
    model.eval().to(cfg.device)
    return model, 384


def _load_miewid(cfg: PipelineConfig):
    from transformers import AutoModel
    model = AutoModel.from_pretrained("conservationxlabs/miewid-msv3", trust_remote_code=True)
    model.eval().to(cfg.device)
    return model, 440


def _load_dinov2(cfg: PipelineConfig):
    model = torch.hub.load(
        "facebookresearch/dinov2",
        cfg.dinov2_model_name,
        pretrained=True,
    )
    model.eval().to(cfg.device)
    return model, cfg.dinov2_input_size


def _load_model(cfg: PipelineConfig):
    """Load the embedding model and return (model, input_size)."""
    loaders = {
        "megadescriptor-l-384": _load_megadescriptor,
        "miewid-msv3": _load_miewid,
        "dinov2": _load_dinov2,
    }
    name = cfg.emb_model
    if name not in loaders:
        raise ValueError(f"Unknown emb_model: {name!r}. Choose from {list(loaders)}")
    logger.info("Loading embedding model: %s", name)
    return loaders[name](cfg)


def _make_transform(size: int):
    return T.Compose([
        T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
    ])


def _apply_mask_to_image(img: Image.Image, mask: np.ndarray) -> Image.Image:
    """Zero out background pixels using the binary mask."""
    arr = np.array(img)
    mask_3c = np.stack([mask] * 3, axis=-1)
    arr = arr * mask_3c
    return Image.fromarray(arr)


def _crop_image_torso(img: Image.Image) -> Image.Image:
    """Centre 60% x 60% crop used by the best historical lynx run."""
    width, height = img.size
    left = int(0.20 * width)
    top = int(0.20 * height)
    right = int(0.80 * width)
    bottom = int(0.80 * height)
    return img.crop((left, top, right, bottom))


def _apply_embedding_crop(img: Image.Image, cfg: PipelineConfig) -> Image.Image:
    if cfg.emb_crop_mode == "torso":
        return _crop_image_torso(img)
    return img


def extract_global_embeddings(
    image_paths: list[str],
    masks: list[np.ndarray],
    cfg: PipelineConfig,
    cache_path: Path | None = None,
) -> np.ndarray:
    """Extract global embeddings using the configured model, L2-normalised."""
    if cache_path is not None and Path(cache_path).exists():
        logger.info("Loading cached %s embeddings from %s", cfg.emb_model, cache_path)
        return np.load(cache_path)

    model, input_size = _load_model(cfg)
    tfm = _make_transform(input_size)

    all_embs = []
    for i in range(0, len(image_paths), cfg.batch_size):
        batch_paths = image_paths[i : i + cfg.batch_size]
        batch_masks = masks[i : i + cfg.batch_size]
        tensors = []
        for p, m in zip(batch_paths, batch_masks):
            img = Image.open(p).convert("RGB")
            if cfg.emb_msrcr:
                img = _msrcr_pil(img)
            img_for_embedding = _apply_mask_to_image(img, m) if cfg.emb_mask_background else img
            img_cropped = _apply_embedding_crop(img_for_embedding, cfg)
            tensors.append(tfm(img_cropped))

        x = torch.stack(tensors).to(cfg.device)

        with torch.no_grad():
            out = model(x)  # (B, D) CLS token
        all_embs.append(out.cpu().float().numpy())

        if (i + cfg.batch_size) % (cfg.batch_size * 10) == 0:
            logger.info(
                "  %s embeddings: %d / %d", cfg.emb_model, min(i + cfg.batch_size, len(image_paths)), len(image_paths)
            )

    embs = np.vstack(all_embs)
    # L2 normalise
    norms = np.linalg.norm(embs, axis=1, keepdims=True).clip(min=1e-8)
    embs = (embs / norms).astype(np.float32)

    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, embs)
        logger.info("Saved %s embeddings to %s", cfg.emb_model, cache_path)

    logger.info("%s global embeddings: shape %s", cfg.emb_model, embs.shape)
    return embs


def compute_embedding_similarity(embs: np.ndarray) -> np.ndarray:
    """Cosine similarity matrix from L2-normalised embeddings."""
    return (embs @ embs.T).astype(np.float32)
