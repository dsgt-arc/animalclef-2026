#!/usr/bin/env python3
"""
Lynx LightGBM Pair-Classifier Experiment — Hybrid Original + UV Space.

Architecture (from user spec):
  - **Global matching in original image space**: MiewID embeddings on
    the (optionally enhanced) original image.
  - **Local feature matching in UV space**: DISK+LightGlue and SIFT+AdaLAM
    on Fauna3D's canonical UV texture maps (pre-cached at
    {data_dir}/lynx_cache/uv_textures/{stem}_uv.npy).
  - **Local feature matching in original space**: Same branches on the
    original (or color-normed) images, for comparison.
  - **LightGBM pair classifier**: Learns which signals are informative
    from 30+ per-pair statistics across all branches.

Preprocessing options:
  --color-norm  : CLAHE nighttime preprocessing before feature extraction
  --sr-ckpt     : path to trained super-resolution model for nighttime
                  image denoising (train separately with --train-sr)
  --train-sr    : train the SR model on daytime images before running
  --uv-cache    : path to cached Fauna UV textures directory
  --fauna-cache : path to cached Fauna structural features (.npy)

Performance note on Fauna3D:
  Fauna3D (CVPR 2024) produces noisy reconstructions on ~40% of lynx images
  (nighttime camera traps). The class_vector regresses ARI when used in
  linear fusion. However, the UV texture maps can still provide useful local
  features when preprocessed with CLAHE/SR, and LightGBM can learn to
  downweight noisy UV pairs. See docs/concepts/fauna3d-performance-regression-lynx.md.

Evaluation: 5-fold GroupKFold CV by identity, ARI metric.
"""

import argparse
import gc
import json
import logging
import os
import random
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageFile, UnidentifiedImageError
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader

import lightgbm as lgb
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.metrics import adjusted_rand_score

import igraph as ig
import leidenalg as la

import kornia
import kornia.feature as KF

from transformers import AutoModel
from transformers.modeling_utils import PreTrainedModel

warnings.filterwarnings("ignore")
ImageFile.LOAD_TRUNCATED_IMAGES = True

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("lynx_lgbm")

# ---------------------------------------------------------------------------
# Device + seed
# ---------------------------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IS_CUDA = DEVICE.type == "cuda"
SEED = 42


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if IS_CUDA:
        torch.cuda.manual_seed_all(seed)


seed_everything(SEED)

if IS_CUDA:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

# ---------------------------------------------------------------------------
# Hyperparameters (from Evan's lynx config)
# ---------------------------------------------------------------------------
RETRIEVAL_K = 40          # kNN neighborhood for test pairs
PAIR_K = 20               # top pairs for local matching (test)
TRAIN_RETRIEVAL_K = 30    # kNN for train labeled-pair construction
TRAIN_PAIR_TOPK = 48
MAX_POS_PER_IMG = 6
MAX_NEG_PER_IMG = 6

# Leiden clustering
TAU_CORE = 0.93
TAU_EXPAND = 0.88
LEIDEN_RESOLUTION = 0.02
LEIDEN_EDGE_FLOOR = 0.82
MIN_COMMON_NBRS = 2
MIN_LG_STRONG = 3         # min s08 matches for expand edge
MIN_K_MATCHES = 8          # min kornia-sift matches for expand edge

# LightGBM
PAIR_MODEL_PARAMS = dict(
    objective="binary",
    n_estimators=250,
    learning_rate=0.06,
    num_leaves=63,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=0.5,
    is_unbalance=True,
    n_jobs=-1,
    random_state=SEED,
    verbose=-1,
)

# Global model
MIEWID_IMAGE_SIZE = 512
MIEWID_MEAN = (0.485, 0.456, 0.406)
MIEWID_STD = (0.229, 0.224, 0.225)
TORSO_CROP_FRAC = 0.6

# Local matching
LOCAL_MAX_SIDE = 512
LOCAL_MAX_KP = 2048
DISK_LIGHTGLUE_THRESHOLD = 0.10

# DataLoader
BATCH_SIZE = 48 if IS_CUDA else 16
NUM_WORKERS = min(4, os.cpu_count() or 2)

# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def maybe_empty_cache():
    gc.collect()
    if IS_CUDA:
        torch.cuda.empty_cache()


class SquarePad:
    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        m = max(w, h)
        pad_l = (m - w) // 2
        pad_t = (m - h) // 2
        pad_r = m - w - pad_l
        pad_b = m - h - pad_t
        return T.functional.pad(img, [pad_l, pad_t, pad_r, pad_b], fill=0)


class TorsoCrop:
    """Center crop to keep only the torso region."""

    def __init__(self, frac: float = 0.6):
        self.frac = frac

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        cw, ch = int(w * self.frac), int(h * self.frac)
        left = (w - cw) // 2
        top = (h - ch) // 2
        return img.crop((left, top, left + cw, top + ch))


class ImagePathDataset(Dataset):
    def __init__(self, paths: List[str], transform=None):
        self.paths = paths
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        try:
            img = Image.open(self.paths[idx]).convert("RGB")
        except (OSError, ValueError, UnidentifiedImageError):
            img = Image.new("RGB", (256, 256))
        if self.transform:
            img = self.transform(img)
        return img, idx


# ---------------------------------------------------------------------------
# Global features: MiewID with torso crop
# ---------------------------------------------------------------------------


def _patch_transformers_compat():
    if not hasattr(PreTrainedModel, "all_tied_weights_keys"):
        @property
        def all_tied_weights_keys(self):
            keys = getattr(self, "_tied_weights_keys", None) or []
            return {k: k for k in keys}
        PreTrainedModel.all_tied_weights_keys = all_tied_weights_keys


class MiewIDWrapper(nn.Module):
    def __init__(self):
        super().__init__()
        _patch_transformers_compat()
        self.backbone = AutoModel.from_pretrained(
            "conservationxlabs/miewid-msv3",
            trust_remote_code=True,
            revision="main",
            code_revision="main",
        )

    def forward(self, x):
        return self.backbone(x)


def get_global_transform(use_torso_crop: bool = True) -> T.Compose:
    steps = []
    if use_torso_crop:
        steps.append(TorsoCrop(TORSO_CROP_FRAC))
    steps.extend([
        SquarePad(),
        T.Resize((MIEWID_IMAGE_SIZE, MIEWID_IMAGE_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=MIEWID_MEAN, std=MIEWID_STD),
    ])
    return T.Compose(steps)


@torch.inference_mode()
def extract_global_features(
    model: nn.Module,
    image_paths: List[str],
    use_torso_crop: bool = True,
    cache_path: Optional[Path] = None,
) -> torch.Tensor:
    if cache_path and cache_path.exists():
        logger.info("Loading cached global features from %s", cache_path)
        return torch.from_numpy(np.load(str(cache_path)))

    transform = get_global_transform(use_torso_crop)
    dataset = ImagePathDataset(image_paths, transform=transform)
    loader = DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=IS_CUDA,
    )

    all_feats = []
    for images, _ in tqdm(loader, desc="Global features", leave=False):
        images = images.to(DEVICE, non_blocking=True)
        if IS_CUDA:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                feats = model(images) + model(torch.flip(images, dims=[3]))
        else:
            feats = model(images) + model(torch.flip(images, dims=[3]))
        feats = torch.nn.functional.normalize(feats.float(), p=2, dim=1)
        all_feats.append(feats.cpu().half())

    result = torch.cat(all_feats, dim=0) if all_feats else torch.empty(0, 0)

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            np.save(str(cache_path), result.numpy())
            logger.info("Saved global features to %s", cache_path)
        except OSError:
            logger.warning("Could not save global features cache (disk quota?)")

    return result


# ---------------------------------------------------------------------------
# Color normalization (CLAHE + brightness for nighttime camera traps)
# ---------------------------------------------------------------------------


def apply_clahe(image: np.ndarray, clip_limit: float = 3.0) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_chan)
    return cv2.cvtColor(cv2.merge([l_enhanced, a_chan, b_chan]), cv2.COLOR_LAB2BGR)


def normalize_brightness(image: np.ndarray, target: float = 128.0) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = cv2.split(hsv)
    mean_v = v.mean()
    if mean_v < 1.0:
        return image
    v = np.clip(v * (target / mean_v), 0, 255)
    return cv2.cvtColor(cv2.merge([h, s, v]).astype(np.uint8), cv2.COLOR_HSV2BGR)


def is_nighttime(image: np.ndarray, threshold: float = 60.0) -> bool:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return float(hsv[:, :, 2].mean()) < threshold


def get_brightness(image: np.ndarray) -> float:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return float(hsv[:, :, 2].mean())


def preprocess_nighttime(image: np.ndarray) -> np.ndarray:
    out = normalize_brightness(image, target=128.0)
    out = apply_clahe(out, clip_limit=3.0)
    return out


def color_normalize_images(
    image_paths: List[str],
    output_dir: Path,
) -> Tuple[List[str], List[float], List[bool]]:
    """Apply CLAHE to nighttime images. Returns new paths, brightness, nighttime flags."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_paths = []
    brightnesses = []
    nighttime_flags = []

    for p in tqdm(image_paths, desc="Color normalizing", leave=False):
        img = cv2.imread(p)
        if img is None:
            out_paths.append(p)
            brightnesses.append(0.0)
            nighttime_flags.append(False)
            continue

        brightness = get_brightness(img)
        brightnesses.append(brightness)
        night = brightness < 60.0
        nighttime_flags.append(night)

        if night:
            enhanced = preprocess_nighttime(img)
            out_path = str(output_dir / Path(p).name)
            cv2.imwrite(out_path, enhanced)
            out_paths.append(out_path)
        else:
            out_paths.append(p)

    n_night = sum(nighttime_flags)
    logger.info("Color norm: %d/%d nighttime images enhanced", n_night, len(image_paths))
    return out_paths, brightnesses, nighttime_flags


# ---------------------------------------------------------------------------
# Super-resolution denoising (camera-trap degradation model)
# ---------------------------------------------------------------------------

class _SRConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class LightweightRestorationNet(nn.Module):
    """Small U-Net that learns to undo camera-trap degradation (noise, low-light, JPEG)."""

    def __init__(self, base_features: int = 32):
        super().__init__()
        bf = base_features
        self.enc1 = _SRConvBlock(3, bf)
        self.enc2 = _SRConvBlock(bf, bf * 2)
        self.enc3 = _SRConvBlock(bf * 2, bf * 4)
        self.bottleneck = _SRConvBlock(bf * 4, bf * 8)
        self.up3 = nn.ConvTranspose2d(bf * 8, bf * 4, 2, stride=2)
        self.dec3 = _SRConvBlock(bf * 8, bf * 4)
        self.up2 = nn.ConvTranspose2d(bf * 4, bf * 2, 2, stride=2)
        self.dec2 = _SRConvBlock(bf * 4, bf * 2)
        self.up1 = nn.ConvTranspose2d(bf * 2, bf, 2, stride=2)
        self.dec1 = _SRConvBlock(bf * 2, bf)
        self.final = nn.Conv2d(bf, 3, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return torch.sigmoid(self.final(d1))


def _degrade_patch(
    image: np.ndarray, darkness: float, noise_sigma: float, jpeg_q: int
) -> np.ndarray:
    """Apply camera-trap-like degradation: darken + noise + JPEG compress."""
    rng = np.random.default_rng()
    img_f = image.astype(np.float32) * darkness
    noise = rng.normal(0, noise_sigma, img_f.shape).astype(np.float32)
    img_f = np.clip(img_f + noise, 0, 255).astype(np.uint8)
    _, encoded = cv2.imencode(".jpg", img_f, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_q])
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


class _DegradationDataset(Dataset):
    """Creates (degraded, clean) patch pairs on-the-fly from daytime images."""

    def __init__(self, image_paths: List[str], patch_size: int = 128, patches_per_image: int = 4):
        self.image_paths = image_paths
        self.patch_size = patch_size
        self.patches_per_image = patches_per_image
        self.rng = np.random.default_rng(42)

    def __len__(self):
        return len(self.image_paths) * self.patches_per_image

    def __getitem__(self, idx):
        img_idx = idx // self.patches_per_image
        img = cv2.imread(self.image_paths[img_idx])
        ps = self.patch_size
        if img is None:
            blank = torch.zeros(3, ps, ps)
            return blank, blank
        h, w = img.shape[:2]
        if h < ps or w < ps:
            img = cv2.resize(img, (max(w, ps), max(h, ps)))
            h, w = img.shape[:2]
        y = self.rng.integers(0, h - ps + 1)
        x = self.rng.integers(0, w - ps + 1)
        clean = img[y:y + ps, x:x + ps]
        degraded = _degrade_patch(
            clean,
            darkness=self.rng.uniform(0.15, 0.45),
            noise_sigma=self.rng.uniform(10.0, 40.0),
            jpeg_q=int(self.rng.integers(30, 71)),
        )
        clean_t = torch.from_numpy(clean).permute(2, 0, 1).float() / 255.0
        degraded_t = torch.from_numpy(degraded).permute(2, 0, 1).float() / 255.0
        return degraded_t, clean_t


def compute_psnr(pred: np.ndarray, target: np.ndarray) -> float:
    mse = np.mean((pred.astype(np.float64) - target.astype(np.float64)) ** 2)
    if mse < 1e-10:
        return float("inf")
    return 10.0 * np.log10(255.0 ** 2 / mse)


def train_sr_model(
    daytime_paths: List[str],
    output_path: Path,
    epochs: int = 20,
    device: torch.device = DEVICE,
) -> dict:
    """Train lightweight SR model on daytime images via PSNR metric."""
    dataset = _DegradationDataset(daytime_paths, patch_size=128, patches_per_image=4)
    loader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=4, pin_memory=True)
    model = LightweightRestorationNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_history = []
    final_psnr = 0.0

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        n = 0
        for degraded, clean in loader:
            degraded, clean = degraded.to(device), clean.to(device)
            pred = model(degraded)
            loss = torch.nn.functional.mse_loss(pred, clean)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n += 1
        scheduler.step()
        avg = epoch_loss / max(n, 1)
        loss_history.append(avg)
        with torch.no_grad():
            pred_np = (pred[0].cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
            clean_np = (clean[0].cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
            final_psnr = compute_psnr(pred_np, clean_np)
        if (epoch + 1) % 5 == 0:
            logger.info("  SR epoch %d/%d — loss: %.6f, PSNR: %.2f dB", epoch + 1, epochs, avg, final_psnr)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_path)
    logger.info("Saved SR model to %s (final PSNR: %.2f dB)", output_path, final_psnr)
    return {"final_psnr": final_psnr, "final_loss": loss_history[-1]}


@torch.no_grad()
def enhance_nighttime_images(
    sr_model: LightweightRestorationNet,
    image_paths: List[str],
    nighttime_flags: List[bool],
    output_dir: Path,
) -> List[str]:
    """Apply SR enhancement to nighttime images only. Returns updated paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out = []
    n_enhanced = 0
    for p, is_night in zip(image_paths, nighttime_flags):
        if not is_night:
            out.append(p)
            continue
        out_path = str(output_dir / Path(p).name)
        if Path(out_path).exists():
            out.append(out_path)
            n_enhanced += 1
            continue
        img = cv2.imread(p)
        if img is None:
            out.append(p)
            continue
        h, w = img.shape[:2]
        pad_h, pad_w = (8 - h % 8) % 8, (8 - w % 8) % 8
        padded = cv2.copyMakeBorder(img, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
        t = torch.from_numpy(padded).permute(2, 0, 1).float().unsqueeze(0) / 255.0
        t = t.to(next(sr_model.parameters()).device)
        pred = sr_model(t)
        result = (pred[0].cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)[:h, :w]
        cv2.imwrite(out_path, result)
        out.append(out_path)
        n_enhanced += 1
    logger.info("SR enhancement: %d nighttime images enhanced", n_enhanced)
    return out


# ---------------------------------------------------------------------------
# UV texture loading (pre-cached from Fauna3D)
# ---------------------------------------------------------------------------


def load_uv_textures(
    image_paths: List[str],
    uv_cache_dir: Path,
) -> List[Optional[np.ndarray]]:
    """Load pre-cached Fauna3D UV textures for each image.

    UV textures are stored as {stem}_uv.npy in uv_cache_dir.
    Returns None for images without a cached UV texture.
    """
    textures = []
    n_found = 0
    for path in image_paths:
        stem = Path(path).stem
        uv_path = uv_cache_dir / f"{stem}_uv.npy"
        if uv_path.exists():
            textures.append(np.load(str(uv_path)))
            n_found += 1
        else:
            textures.append(None)
    logger.info("UV textures loaded: %d / %d", n_found, len(image_paths))
    return textures


def load_uv_rgb_tensor(uv_texture: np.ndarray, max_side: int = 512) -> torch.Tensor:
    """Convert a UV texture (H,W,3 uint8 BGR) to an RGB float tensor for feature extraction."""
    rgb = cv2.cvtColor(uv_texture, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    if max(h, w) > max_side:
        scale = max_side / max(h, w)
        new_size = (max(16, int(w * scale)), max(16, int(h * scale)))
        rgb = cv2.resize(rgb, new_size)
    arr = rgb.astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


# ---------------------------------------------------------------------------
# Local features: kornia DISK + LightGlue
# ---------------------------------------------------------------------------


def load_rgb_tensor(path: str, max_side: int = LOCAL_MAX_SIDE) -> torch.Tensor:
    try:
        img = Image.open(path).convert("RGB")
    except (OSError, ValueError, UnidentifiedImageError):
        return torch.zeros((3, max_side, max_side), dtype=torch.float32)
    if max(img.size) > max_side:
        scale = max_side / max(img.size)
        new_size = (max(16, int(img.size[0] * scale)), max(16, int(img.size[1] * scale)))
        img = img.resize(new_size, Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


class DISKLightGlueMatcherKornia:
    """DISK keypoint detection + LightGlue matching via kornia."""

    def __init__(self, max_kp: int, device: torch.device):
        self.device = device
        self.max_kp = max_kp
        self.disk = KF.DISK.from_pretrained("depth").to(device).eval()
        self.lg = KF.LightGlue("disk").to(device).eval()

    @torch.inference_mode()
    def extract(self, image: torch.Tensor) -> Dict[str, Any]:
        try:
            inp = image.unsqueeze(0).to(self.device)
            feats = self.disk(inp, n=self.max_kp)
            kp = feats[0].keypoints  # (K, 2)
            desc = feats[0].descriptors  # (K, D)
            scores = feats[0].detection_scores  # (K,)
            return {
                "keypoints": kp.unsqueeze(0).cpu(),  # (1, K, 2)
                "descriptors": desc.unsqueeze(0).cpu(),  # (1, K, D)
                "scores": scores.unsqueeze(0).cpu(),  # (1, K)
                "hw": tuple(image.shape[-2:]),
            }
        except Exception:
            return self._empty(image)

    def _empty(self, image: torch.Tensor) -> Dict[str, Any]:
        return {
            "keypoints": torch.empty((1, 0, 2)),
            "descriptors": torch.empty((1, 0, 128)),
            "scores": torch.empty((1, 0)),
            "hw": tuple(image.shape[-2:]),
        }

    @torch.inference_mode()
    def match_summary(
        self, feats0: Dict[str, Any], feats1: Dict[str, Any], prefix: str
    ) -> Dict[str, float]:
        nk0 = feats0["keypoints"].shape[1]
        nk1 = feats1["keypoints"].shape[1]

        zero = {
            f"{prefix}_n": 0, f"{prefix}_ratio": 0.0,
            f"{prefix}_mean": 0.0, f"{prefix}_sum": 0.0,
            f"{prefix}_s05": 0, f"{prefix}_s08": 0,
        }
        if nk0 == 0 or nk1 == 0:
            return zero

        try:
            input_dict = {
                "image0": {
                    "keypoints": feats0["keypoints"].to(self.device),
                    "descriptors": feats0["descriptors"].to(self.device),
                },
                "image1": {
                    "keypoints": feats1["keypoints"].to(self.device),
                    "descriptors": feats1["descriptors"].to(self.device),
                },
            }
            # Add image_size required by kornia LightGlue (expects [W, H] format)
            h0, w0 = feats0["hw"]
            h1, w1 = feats1["hw"]
            input_dict["image0"]["image_size"] = torch.tensor([[w0, h0]], device=self.device)
            input_dict["image1"]["image_size"] = torch.tensor([[w1, h1]], device=self.device)

            out = self.lg(input_dict)
        except Exception:
            return zero

        # kornia LightGlue returns matches0 (1, M) and matching_scores0 (1, M)
        matches = out.get("matches0", None)
        scores = out.get("matching_scores0", None)

        if matches is None:
            return zero

        matches = matches[0].cpu()  # (M,) — value -1 means unmatched
        valid = matches >= 0
        nm = int(valid.sum().item())

        if scores is not None:
            scores = scores[0].cpu()
            valid_scores = scores[valid] if nm > 0 else torch.tensor([])
        else:
            valid_scores = torch.ones(nm)

        ratio = float(nm / max(1, min(nk0, nk1)))
        mean_s = float(valid_scores.mean().item()) if nm > 0 else 0.0
        sum_s = float(valid_scores.sum().item()) if nm > 0 else 0.0
        s05 = int((valid_scores >= 0.5).sum().item()) if nm > 0 else 0
        s08 = int((valid_scores >= 0.8).sum().item()) if nm > 0 else 0

        return {
            f"{prefix}_n": nm,
            f"{prefix}_ratio": ratio,
            f"{prefix}_mean": mean_s,
            f"{prefix}_sum": sum_s,
            f"{prefix}_s05": s05,
            f"{prefix}_s08": s08,
        }


class KorniaSIFTBranch:
    """Kornia SIFT + AdaLAM matching."""

    def __init__(self, max_kp: int, device: torch.device):
        self.device = device
        self.sift = KF.SIFTFeature(num_features=max_kp, rootsift=True, device=device)

    @torch.inference_mode()
    def extract(self, image: torch.Tensor) -> Dict[str, Any]:
        try:
            x = image.unsqueeze(0).to(self.device)
            gray = kornia.color.rgb_to_grayscale(x)
            lafs, resp, desc = self.sift(gray)
            return {
                "lafs": lafs.cpu(), "descriptors": desc.cpu(),
                "hw": tuple(gray.shape[-2:]),
            }
        except Exception:
            return {"lafs": torch.empty(1, 0, 2, 3), "descriptors": torch.empty(1, 0, 128), "hw": (64, 64)}

    @torch.inference_mode()
    def match_summary(
        self, feats0: Dict[str, Any], feats1: Dict[str, Any], prefix: str
    ) -> Dict[str, float]:
        desc0 = feats0["descriptors"][0].to(self.device)
        desc1 = feats1["descriptors"][0].to(self.device)

        zero = {
            f"{prefix}_n": 0, f"{prefix}_ratio": 0.0,
            f"{prefix}_dmean": 9.0, f"{prefix}_dmed": 9.0, f"{prefix}_inv": 0.0,
        }
        if desc0.shape[0] == 0 or desc1.shape[0] == 0:
            return zero

        try:
            lafs0 = feats0["lafs"].to(self.device)
            lafs1 = feats1["lafs"].to(self.device)
            dists, idxs = KF.match_adalam(
                desc0, desc1, lafs0, lafs1,
                hw1=feats0["hw"], hw2=feats1["hw"],
            )
        except Exception:
            return zero

        d = dists.view(-1).cpu().numpy() if len(dists) else np.array([], dtype=np.float32)
        nm = int(idxs.shape[0])
        nk0, nk1 = int(desc0.shape[0]), int(desc1.shape[0])
        ratio = float(nm / max(1, min(nk0, nk1)))
        dmean = float(d.mean()) if nm > 0 else 9.0
        dmed = float(np.median(d)) if nm > 0 else 9.0
        inv = float((1.0 / (1e-6 + d)).mean()) if nm > 0 else 0.0

        return {
            f"{prefix}_n": nm, f"{prefix}_ratio": ratio,
            f"{prefix}_dmean": dmean, f"{prefix}_dmed": dmed, f"{prefix}_inv": inv,
        }


class LocalFeatureCache:
    """Cache local features per image, compute pairwise match statistics."""

    def __init__(self, image_paths: List[str], device: torch.device):
        self.image_paths = image_paths
        self.device = device
        self.disk_lg = DISKLightGlueMatcherKornia(LOCAL_MAX_KP, device)
        self.sift = KorniaSIFTBranch(LOCAL_MAX_KP, device)
        self._disk_cache: Dict[int, Dict] = {}
        self._sift_cache: Dict[int, Dict] = {}
        self._image_cache: Dict[int, torch.Tensor] = {}

    def _get_image(self, idx: int) -> torch.Tensor:
        if idx not in self._image_cache:
            self._image_cache[idx] = load_rgb_tensor(self.image_paths[idx])
        return self._image_cache[idx]

    def _get_disk(self, idx: int) -> Dict:
        if idx not in self._disk_cache:
            self._disk_cache[idx] = self.disk_lg.extract(self._get_image(idx))
        return self._disk_cache[idx]

    def _get_sift(self, idx: int) -> Dict:
        if idx not in self._sift_cache:
            self._sift_cache[idx] = self.sift.extract(self._get_image(idx))
        return self._sift_cache[idx]

    def summarize_pair(self, i: int, j: int) -> Dict[str, float]:
        out: Dict[str, float] = {}
        # DISK + LightGlue
        out.update(self.disk_lg.match_summary(
            self._get_disk(i), self._get_disk(j), prefix="disk_lg"))
        # SIFT + AdaLAM
        out.update(self.sift.match_summary(
            self._get_sift(i), self._get_sift(j), prefix="sift_adalam"))
        return out

    def clear_images(self):
        """Free image cache to save memory; feature caches are kept."""
        self._image_cache.clear()


class UVLocalFeatureCache:
    """Cache local features extracted from Fauna3D UV textures.

    This is the "local features in UV space" complement to the original-space
    LocalFeatureCache. UV textures normalize pose/geometry, so keypoint
    matching is more reliable for same-identity pairs with different viewpoints.
    """

    def __init__(self, uv_textures: List[Optional[np.ndarray]], device: torch.device):
        self.uv_textures = uv_textures
        self.device = device
        self.disk_lg = DISKLightGlueMatcherKornia(LOCAL_MAX_KP, device)
        self.sift = KorniaSIFTBranch(LOCAL_MAX_KP, device)
        self._disk_cache: Dict[int, Dict] = {}
        self._sift_cache: Dict[int, Dict] = {}

    def _get_uv_tensor(self, idx: int) -> Optional[torch.Tensor]:
        uv = self.uv_textures[idx]
        if uv is None:
            return None
        return load_uv_rgb_tensor(uv)

    def _get_disk(self, idx: int) -> Optional[Dict]:
        if idx in self._disk_cache:
            return self._disk_cache[idx]
        t = self._get_uv_tensor(idx)
        if t is None:
            self._disk_cache[idx] = None
            return None
        feats = self.disk_lg.extract(t)
        self._disk_cache[idx] = feats
        return feats

    def _get_sift(self, idx: int) -> Optional[Dict]:
        if idx in self._sift_cache:
            return self._sift_cache[idx]
        t = self._get_uv_tensor(idx)
        if t is None:
            self._sift_cache[idx] = None
            return None
        feats = self.sift.extract(t)
        self._sift_cache[idx] = feats
        return feats

    def summarize_pair(self, i: int, j: int) -> Dict[str, float]:
        """Compute UV-space match statistics for a pair."""
        out: Dict[str, float] = {}

        # DISK+LightGlue on UV textures
        di, dj = self._get_disk(i), self._get_disk(j)
        if di is not None and dj is not None:
            out.update(self.disk_lg.match_summary(di, dj, prefix="uv_disk_lg"))
        else:
            out.update({
                "uv_disk_lg_n": 0, "uv_disk_lg_ratio": 0.0,
                "uv_disk_lg_mean": 0.0, "uv_disk_lg_sum": 0.0,
                "uv_disk_lg_s05": 0, "uv_disk_lg_s08": 0,
            })

        # SIFT+AdaLAM on UV textures
        si, sj = self._get_sift(i), self._get_sift(j)
        if si is not None and sj is not None:
            out.update(self.sift.match_summary(si, sj, prefix="uv_sift_adalam"))
        else:
            out.update({
                "uv_sift_adalam_n": 0, "uv_sift_adalam_ratio": 0.0,
                "uv_sift_adalam_dmean": 9.0, "uv_sift_adalam_dmed": 9.0,
                "uv_sift_adalam_inv": 0.0,
            })

        # UV availability flag (LightGBM can learn to weight UV-available pairs differently)
        out["uv_available_i"] = int(self.uv_textures[i] is not None)
        out["uv_available_j"] = int(self.uv_textures[j] is not None)
        out["uv_available_both"] = int(di is not None and dj is not None)

        return out


# ---------------------------------------------------------------------------
# GPU kNN retrieval
# ---------------------------------------------------------------------------


@torch.inference_mode()
def topk_search(
    query: torch.Tensor, gallery: torch.Tensor, k: int,
    exclude_self: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    n_q, n_g = query.shape[0], gallery.shape[0]
    if n_q == 0 or n_g == 0 or k <= 0:
        return np.empty((n_q, 0), dtype=np.int32), np.empty((n_q, 0), dtype=np.float32)

    ek = min(k + (1 if exclude_self else 0), n_g)
    gallery_dev = gallery.to(DEVICE, dtype=torch.float32)
    gallery_t = gallery_dev.t().contiguous()

    idx_parts, sim_parts = [], []
    chunk = 2048
    for start in range(0, n_q, chunk):
        end = min(n_q, start + chunk)
        q = query[start:end].to(DEVICE, dtype=torch.float32)
        sims = q @ gallery_t
        if exclude_self:
            for r in range(end - start):
                g_idx = start + r
                if g_idx < n_g:
                    sims[r, g_idx] = -1e9
        vals, ids = torch.topk(sims, k=ek, dim=1, largest=True, sorted=True)
        idx_parts.append(ids.cpu().numpy().astype(np.int32))
        sim_parts.append(vals.cpu().numpy().astype(np.float32))

    del gallery_dev, gallery_t
    idx_all = np.concatenate(idx_parts, axis=0)[:, :k]
    sim_all = np.concatenate(sim_parts, axis=0)[:, :k]
    return idx_all, sim_all


def build_neighbor_sets(knn_idx: np.ndarray) -> List[set]:
    return [set(map(int, row.tolist())) for row in knn_idx]


def unique_sym_pairs(knn_idx: np.ndarray, knn_sim: np.ndarray):
    seen = set()
    pairs = []
    for i, row in enumerate(knn_idx):
        for rank, j in enumerate(row):
            j = int(j)
            if i == j:
                continue
            a, b = (i, j) if i < j else (j, i)
            if (a, b) in seen:
                continue
            seen.add((a, b))
            pairs.append((a, b, float(knn_sim[i, rank]), rank))
    return pairs


def directed_pairs(knn_idx: np.ndarray, knn_sim: np.ndarray):
    pairs = []
    for i, row in enumerate(knn_idx):
        for rank, j in enumerate(row):
            pairs.append((i, int(j), float(knn_sim[i, rank]), rank))
    return pairs


# ---------------------------------------------------------------------------
# Pair feature construction
# ---------------------------------------------------------------------------

NON_FEATURE_COLS = {"i", "j", "label"}


def orientation_features(a, b) -> Tuple[int, int]:
    if pd.isna(a) or pd.isna(b):
        return 0, 1
    return int(str(a) == str(b)), 0


def common_neighbor_count(i: int, j: int, nbrs: List[set]) -> int:
    return len(nbrs[i].intersection(nbrs[j]))


def build_pair_features(
    meta: pd.DataFrame,
    pairs: list,
    local_cache: LocalFeatureCache,
    nbrs: List[set],
    with_label: bool,
    brightnesses: Optional[List[float]] = None,
    nighttime_flags: Optional[List[bool]] = None,
    fauna_feats: Optional[np.ndarray] = None,
    global_idx_map: Optional[np.ndarray] = None,
    uv_cache: Optional["UVLocalFeatureCache"] = None,
) -> pd.DataFrame:
    """Build per-pair feature DataFrame.

    pairs: list of (i, j, sim_global, rank_ij) — i, j index into meta.
    global_idx_map: maps fold-local index → global index (for fauna/brightness/uv lookup).
    """
    rows = []
    for i, j, sim_global, rank_ij in tqdm(pairs, desc="Pair features", leave=False):
        row_i = meta.iloc[i]
        row_j = meta.iloc[j]

        orient_same, orient_missing = orientation_features(
            row_i.get("orientation", np.nan),
            row_j.get("orientation", np.nan),
        )

        feats: Dict[str, Any] = {
            "i": i, "j": j,
            "sim_global": float(sim_global),
            "rank_ij": int(rank_ij),
            "orient_same": orient_same,
            "orient_missing": orient_missing,
            "mutual_topk": int((j in nbrs[i]) and (i in nbrs[j])),
            "common_nbrs": common_neighbor_count(i, j, nbrs),
        }

        # Local match features in ORIGINAL image space (DISK+LightGlue, SIFT+AdaLAM)
        gi = global_idx_map[i] if global_idx_map is not None else i
        gj = global_idx_map[j] if global_idx_map is not None else j
        feats.update(local_cache.summarize_pair(gi, gj))

        # Local match features in UV TEXTURE space (DISK+LightGlue, SIFT+AdaLAM on Fauna UV maps)
        if uv_cache is not None:
            feats.update(uv_cache.summarize_pair(gi, gj))

        # Brightness / nighttime features
        if brightnesses is not None:
            bi = brightnesses[gi]
            bj = brightnesses[gj]
            feats["brightness_i"] = bi
            feats["brightness_j"] = bj
            feats["brightness_diff"] = abs(bi - bj)
            feats["brightness_min"] = min(bi, bj)
        if nighttime_flags is not None:
            feats["is_nighttime_i"] = int(nighttime_flags[gi])
            feats["is_nighttime_j"] = int(nighttime_flags[gj])
            feats["both_nighttime"] = int(nighttime_flags[gi] and nighttime_flags[gj])

        # Fauna structural similarity
        if fauna_feats is not None:
            fi = fauna_feats[gi]
            fj = fauna_feats[gj]
            norm_i = np.linalg.norm(fi)
            norm_j = np.linalg.norm(fj)
            if norm_i > 1e-6 and norm_j > 1e-6:
                feats["fauna_struct_sim"] = float(np.dot(fi, fj) / (norm_i * norm_j))
            else:
                feats["fauna_struct_sim"] = 0.0

        if with_label:
            feats["label"] = int(row_i["identity"] == row_j["identity"])

        rows.append(feats)

    return pd.DataFrame(rows)


def get_feature_cols(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if c not in NON_FEATURE_COLS]


# ---------------------------------------------------------------------------
# LightGBM pair model
# ---------------------------------------------------------------------------


def train_pair_model(pair_df: pd.DataFrame, feature_cols: List[str]):
    df = pair_df.fillna(0.0).reset_index(drop=True)
    if len(df) < 10 or df["label"].nunique() < 2:
        return None, None

    # Split for calibration
    vc = df["label"].value_counts()
    if vc.min() >= 2:
        train_df, calib_df = train_test_split(
            df, test_size=0.2, stratify=df["label"], random_state=SEED)
    else:
        train_df, calib_df = df, pd.DataFrame(columns=df.columns)

    model = lgb.LGBMClassifier(**PAIR_MODEL_PARAMS)
    model.fit(train_df[feature_cols], train_df["label"])

    iso = IsotonicRegression(out_of_bounds="clip")
    if len(calib_df) and calib_df["label"].nunique() >= 2:
        raw = model.predict_proba(calib_df[feature_cols])[:, 1]
        iso.fit(raw, calib_df["label"].values)
    else:
        iso.fit(np.array([0.0, 1.0]), np.array([0.0, 1.0]))

    return model, iso


def score_pairs(model, iso, df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
    out = df.copy()
    for c in feature_cols:
        if c not in out.columns:
            out[c] = 0.0
    if len(out) == 0 or model is None:
        out["p_same"] = 0.0
        return out
    raw = model.predict_proba(out[feature_cols].fillna(0.0))[:, 1]
    out["p_same"] = iso.transform(raw)
    return out


# ---------------------------------------------------------------------------
# Leiden clustering
# ---------------------------------------------------------------------------


class UnionFind:
    def __init__(self, n: int):
        self.parent = np.arange(n)
        self.size = np.ones(n, dtype=np.int32)

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = int(self.parent[x])
        return x

    def union(self, a: int, b: int):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]


def _edge_keep_mask(pair_df: pd.DataFrame) -> np.ndarray:
    if len(pair_df) == 0:
        return np.zeros(0, dtype=bool)

    p = pair_df["p_same"].to_numpy(np.float32)

    # Local support columns
    lg_s08_cols = [c for c in pair_df.columns if c.endswith("_s08")]
    k_n_cols = [c for c in pair_df.columns if c.startswith("sift_") and c.endswith("_n")]

    lg_support = (
        pair_df[lg_s08_cols].max(axis=1).to_numpy(np.float32) if lg_s08_cols
        else np.zeros(len(pair_df), dtype=np.float32)
    )
    k_support = (
        pair_df[k_n_cols].max(axis=1).to_numpy(np.float32) if k_n_cols
        else np.zeros(len(pair_df), dtype=np.float32)
    )

    core = p >= TAU_CORE
    expand = (
        (p >= TAU_EXPAND)
        & (pair_df["mutual_topk"].to_numpy(np.int32) == 1)
        & (pair_df["common_nbrs"].to_numpy(np.int32) >= MIN_COMMON_NBRS)
        & ((lg_support >= MIN_LG_STRONG) | (k_support >= MIN_K_MATCHES))
    )
    return core | expand


def cluster_leiden(pair_df: pd.DataFrame, n_test: int) -> np.ndarray:
    if len(pair_df) == 0:
        return np.arange(n_test, dtype=np.int32)

    keep = _edge_keep_mask(pair_df)
    kept = pair_df.loc[keep, ["i", "j", "p_same", "mutual_topk", "common_nbrs"]].copy()
    if len(kept) == 0:
        return np.arange(n_test, dtype=np.int32)

    weights = np.clip(kept["p_same"].to_numpy(np.float64) - LEIDEN_EDGE_FLOOR, 1e-6, None)
    weights *= 1.0 + 0.05 * kept["mutual_topk"].to_numpy(np.float64)
    weights *= 1.0 + 0.02 * np.clip(kept["common_nbrs"].to_numpy(np.float64), 0, 5)

    edges = [(int(r.i), int(r.j)) for r in kept.itertuples(index=False)]
    graph = ig.Graph(n=n_test, edges=edges, directed=False)
    graph.es["weight"] = weights.tolist()

    partition = la.find_partition(
        graph, la.CPMVertexPartition,
        weights="weight",
        resolution_parameter=LEIDEN_RESOLUTION,
        n_iterations=-1,
        seed=SEED,
    )
    labels = np.asarray(partition.membership, dtype=np.int32)
    return pd.factorize(labels)[0].astype(np.int32)


# ---------------------------------------------------------------------------
# Train-pair sampling (adapted from Evan's pipeline)
# ---------------------------------------------------------------------------


def sample_labeled_pairs(
    meta: pd.DataFrame,
    knn_idx: np.ndarray,
    knn_sim: np.ndarray,
) -> list:
    selected = []
    seen = set()
    for i, row in enumerate(knn_idx):
        pos_ct, neg_ct = 0, 0
        for rank, j in enumerate(row):
            j = int(j)
            if i == j:
                continue
            a, b = (i, j) if i < j else (j, i)
            if (a, b) in seen:
                continue
            seen.add((a, b))
            same = int(meta.iloc[a]["identity"] == meta.iloc[b]["identity"])
            if same and pos_ct < MAX_POS_PER_IMG:
                selected.append((a, b, float(knn_sim[i, rank]), rank))
                pos_ct += 1
            elif not same and neg_ct < MAX_NEG_PER_IMG:
                selected.append((a, b, float(knn_sim[i, rank]), rank))
                neg_ct += 1
    return selected


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser(description="Lynx LightGBM pair-classifier experiment")
    p.add_argument("--data-dir", type=str, required=True,
                    help="Path to AnimalCLEF2026 dataset")
    p.add_argument("--output-dir", type=str, default="results/lynx_lgbm")
    p.add_argument("--cache-dir", type=str, default=None,
                    help="Cache dir for features (default: output-dir/cache)")
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--color-norm", action="store_true",
                    help="Apply CLAHE nighttime preprocessing")
    p.add_argument("--fauna-cache", type=str, default=None,
                    help="Path to cached Fauna structural features (.npy)")
    p.add_argument("--uv-cache", type=str, default=None,
                    help="Path to Fauna UV texture cache dir (contains {stem}_uv.npy)")
    p.add_argument("--train-sr", action="store_true",
                    help="Train SR denoising model on daytime images before running")
    p.add_argument("--sr-ckpt", type=str, default=None,
                    help="Path to trained SR model checkpoint (.pt)")
    p.add_argument("--sr-epochs", type=int, default=20,
                    help="SR training epochs (if --train-sr)")
    return p.parse_args()


def main():
    args = parse_args()
    t0 = time.time()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir) if args.cache_dir else output_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # ── Load data ─────────────────────────────────────────────────────────
    logger.info("Loading metadata from %s", data_dir / "metadata.csv")
    meta = pd.read_csv(data_dir / "metadata.csv")

    # Filter to lynx train with labels
    lynx = meta[
        (meta["species"] == "lynx") & (meta["split"] == "train") & meta["identity"].notna()
    ].copy().reset_index(drop=True)
    image_paths_raw = [str(data_dir / p) for p in lynx["path"]]
    labels = lynx["identity"].values
    n = len(lynx)
    n_ids = len(np.unique(labels))
    logger.info("Lynx train: %d images, %d identities", n, n_ids)

    # ── Compute brightness / nighttime flags (always needed for features) ─
    logger.info("=== Computing brightness metadata ===")
    brightnesses: List[float] = []
    nighttime_flags: List[bool] = []
    for p in tqdm(image_paths_raw, desc="Brightness", leave=False):
        img = cv2.imread(p)
        if img is not None:
            b = get_brightness(img)
            brightnesses.append(b)
            nighttime_flags.append(b < 60.0)
        else:
            brightnesses.append(0.0)
            nighttime_flags.append(False)
    n_night = sum(nighttime_flags)
    logger.info("Nighttime images: %d / %d (%.1f%%)", n_night, n, 100 * n_night / max(n, 1))

    # ── Super-resolution denoising (optional) ─────────────────────────────
    sr_model = None
    image_paths_enhanced = list(image_paths_raw)

    if args.train_sr or args.sr_ckpt:
        sr_ckpt_path = Path(args.sr_ckpt) if args.sr_ckpt else cache_dir / "sr_model.pt"

        if args.train_sr and not sr_ckpt_path.exists():
            logger.info("=== Training SR Model on Daytime Images ===")
            daytime_paths = [p for p, is_night in zip(image_paths_raw, nighttime_flags) if not is_night]
            logger.info("  Using %d daytime images for training", len(daytime_paths))
            sr_stats = train_sr_model(daytime_paths, sr_ckpt_path, epochs=args.sr_epochs)
            logger.info("  SR training complete — PSNR: %.2f dB", sr_stats["final_psnr"])

        if sr_ckpt_path.exists():
            logger.info("=== Applying SR Enhancement to Nighttime Images ===")
            sr_model = LightweightRestorationNet().to(DEVICE)
            sr_model.load_state_dict(torch.load(str(sr_ckpt_path), map_location=DEVICE, weights_only=True))
            sr_model.eval()
            sr_dir = cache_dir / "sr_enhanced"
            image_paths_enhanced = enhance_nighttime_images(
                sr_model, image_paths_raw, nighttime_flags, sr_dir,
            )
            del sr_model
            maybe_empty_cache()
        else:
            logger.warning("SR checkpoint not found at %s — skipping SR", sr_ckpt_path)

    # ── Color normalization (CLAHE, applied after SR) ─────────────────────
    image_paths_local = image_paths_enhanced  # paths for local feature extraction

    if args.color_norm:
        logger.info("=== Color Normalization (CLAHE) ===")
        cn_dir = cache_dir / "color_normalized"
        # Apply CLAHE to the (possibly SR-enhanced) images
        image_paths_local, _, _ = color_normalize_images(image_paths_enhanced, cn_dir)

    # ── Global features (on ORIGINAL images, not enhanced) ────────────────
    logger.info("=== Extracting MiewID Global Features (torso crop, original images) ===")
    model = MiewIDWrapper().to(DEVICE).eval()
    global_feats = extract_global_features(
        model, image_paths_raw, use_torso_crop=True,
        cache_path=cache_dir / "miewid_torso_global.npy",
    )
    del model
    maybe_empty_cache()

    # ── Local feature caches ──────────────────────────────────────────────
    # Original-space local features (on enhanced/color-normed images)
    logger.info("=== Initializing Original-Space Local Matchers (DISK+LG, SIFT+AdaLAM) ===")
    local_cache = LocalFeatureCache(image_paths_local, DEVICE)

    # UV-space local features (on Fauna3D canonical UV textures)
    uv_cache: Optional[UVLocalFeatureCache] = None
    uv_cache_dir = None
    if args.uv_cache:
        uv_cache_dir = Path(args.uv_cache)
    else:
        # Auto-detect standard location
        auto_uv = data_dir / "lynx_cache" / "uv_textures"
        if auto_uv.is_dir():
            uv_cache_dir = auto_uv

    if uv_cache_dir is not None and uv_cache_dir.is_dir():
        logger.info("=== Loading UV Textures from %s ===", uv_cache_dir)
        uv_textures = load_uv_textures(image_paths_raw, uv_cache_dir)
        n_uv = sum(1 for t in uv_textures if t is not None)
        if n_uv > 0:
            logger.info("=== Initializing UV-Space Local Matchers (DISK+LG, SIFT+AdaLAM) ===")
            uv_cache = UVLocalFeatureCache(uv_textures, DEVICE)
        else:
            logger.warning("No UV textures found — skipping UV-space branches")
    else:
        logger.info("No UV texture cache — skipping UV-space local matching")

    # ── Fauna structural features (optional) ──────────────────────────────
    fauna_feats = None
    if args.fauna_cache:
        fauna_path = Path(args.fauna_cache)
        if fauna_path.exists():
            fauna_feats = np.load(str(fauna_path))
            if fauna_feats.shape[0] != n:
                logger.warning("Fauna cache has %d rows but expected %d — skipping", fauna_feats.shape[0], n)
                fauna_feats = None
            else:
                logger.info("Loaded Fauna features from %s (%s)", fauna_path, fauna_feats.shape)
        else:
            logger.warning("Fauna cache not found at %s — skipping", fauna_path)

    # ── Cross-validation ──────────────────────────────────────────────────
    logger.info("=== %d-Fold GroupKFold CV ===", args.n_folds)
    gkf = GroupKFold(n_splits=args.n_folds)
    fold_results = []

    for fold_id, (train_idx, test_idx) in enumerate(
        gkf.split(np.zeros(n), groups=labels)
    ):
        logger.info("─── Fold %d ─── train=%d  test=%d", fold_id, len(train_idx), len(test_idx))
        fold_t0 = time.time()

        train_meta = lynx.iloc[train_idx].reset_index(drop=True)
        test_meta = lynx.iloc[test_idx].reset_index(drop=True)
        train_feats = global_feats[train_idx]
        test_feats = global_feats[test_idx]
        train_global_idx = np.array(train_idx, dtype=np.int64)
        test_global_idx = np.array(test_idx, dtype=np.int64)

        # a) Build labeled train pairs
        logger.info("  Building labeled train pairs...")
        tr_knn_idx, tr_knn_sim = topk_search(
            train_feats, train_feats, k=TRAIN_RETRIEVAL_K, exclude_self=True)
        tr_nbrs = build_neighbor_sets(tr_knn_idx)
        tr_pairs = sample_labeled_pairs(train_meta, tr_knn_idx, tr_knn_sim)
        logger.info("  Labeled pairs: %d (pos=%d, neg=%d)",
                     len(tr_pairs),
                     sum(1 for p in tr_pairs if train_meta.iloc[p[0]]["identity"] == train_meta.iloc[p[1]]["identity"]),
                     sum(1 for p in tr_pairs if train_meta.iloc[p[0]]["identity"] != train_meta.iloc[p[1]]["identity"]))

        train_pair_df = build_pair_features(
            train_meta, tr_pairs, local_cache, tr_nbrs,
            with_label=True,
            brightnesses=brightnesses, nighttime_flags=nighttime_flags,
            fauna_feats=fauna_feats, global_idx_map=train_global_idx,
            uv_cache=uv_cache,
        )

        # b) Train LightGBM
        logger.info("  Training LightGBM pair model (%d features)...", len(get_feature_cols(train_pair_df)))
        feature_cols = get_feature_cols(train_pair_df)
        lgbm_model, iso_model = train_pair_model(train_pair_df, feature_cols)
        if lgbm_model is None:
            logger.warning("  Could not train model — using fallback ARI=0")
            fold_results.append({"fold": fold_id, "ARI": 0.0})
            continue

        # Log feature importance
        importances = lgbm_model.feature_importances_
        top_feats = sorted(zip(feature_cols, importances), key=lambda x: -x[1])[:10]
        logger.info("  Top-10 features: %s", ", ".join(f"{f}={v}" for f, v in top_feats))

        # c) Build test pairs
        logger.info("  Building test pairs...")
        te_knn_idx, te_knn_sim = topk_search(
            test_feats, test_feats, k=RETRIEVAL_K, exclude_self=True)
        te_nbrs = build_neighbor_sets(te_knn_idx)
        te_pairs = unique_sym_pairs(
            te_knn_idx[:, :PAIR_K], te_knn_sim[:, :PAIR_K])
        logger.info("  Test candidate pairs: %d", len(te_pairs))

        test_pair_df = build_pair_features(
            test_meta, te_pairs, local_cache, te_nbrs,
            with_label=False,
            brightnesses=brightnesses, nighttime_flags=nighttime_flags,
            fauna_feats=fauna_feats, global_idx_map=test_global_idx,
            uv_cache=uv_cache,
        )

        # d) Score test pairs
        test_pair_df = score_pairs(lgbm_model, iso_model, test_pair_df, feature_cols)

        # e) Leiden clustering
        n_test = len(test_idx)
        cluster_labels = cluster_leiden(test_pair_df, n_test)

        # f) Evaluate
        true_labels = labels[test_idx]
        ari = float(adjusted_rand_score(true_labels, cluster_labels))
        n_pred_clusters = len(np.unique(cluster_labels))
        n_true_clusters = len(np.unique(true_labels))

        fold_elapsed = time.time() - fold_t0
        logger.info(
            "  Fold %d: ARI=%.4f  (pred_k=%d, true_k=%d)  [%.0fs]",
            fold_id, ari, n_pred_clusters, n_true_clusters, fold_elapsed,
        )

        fold_results.append({
            "fold": fold_id,
            "ARI": ari,
            "n_pred_clusters": n_pred_clusters,
            "n_true_clusters": n_true_clusters,
            "n_train_pairs": len(train_pair_df),
            "n_test_pairs": len(test_pair_df),
            "n_features": len(feature_cols),
            "elapsed_seconds": fold_elapsed,
        })

        # Free per-fold memory
        del train_pair_df, test_pair_df, lgbm_model, iso_model
        del tr_knn_idx, tr_knn_sim, te_knn_idx, te_knn_sim
        maybe_empty_cache()

    # ── Report ────────────────────────────────────────────────────────────
    aris = [r["ARI"] for r in fold_results]
    mean_ari = float(np.mean(aris))
    std_ari = float(np.std(aris))

    has_uv = uv_cache is not None
    has_sr = args.train_sr or args.sr_ckpt
    logger.info("╔══════════════════════════════════════════════════════════════╗")
    logger.info("║  LYNX LightGBM ARI: %.4f ± %.4f                          ║", mean_ari, std_ari)
    logger.info("║  Global: MiewID (original space, torso crop)               ║")
    logger.info("║  Local original: DISK+LG, SIFT+AdaLAM                     ║")
    logger.info("║  Local UV-space: %s                                        ║", "YES" if has_uv else "NO")
    logger.info("║  Color norm: %s | SR denoising: %s                         ║",
                "YES" if args.color_norm else "NO", "YES" if has_sr else "NO")
    logger.info("║  Fauna struct: %s                                          ║", "YES" if fauna_feats is not None else "NO")
    logger.info("╚══════════════════════════════════════════════════════════════╝")

    local_branches = ["disk_lightglue_original", "sift_adalam_original"]
    if has_uv:
        local_branches.extend(["disk_lightglue_uv", "sift_adalam_uv"])

    summary = {
        "ARI_mean": mean_ari,
        "ARI_std": std_ari,
        "color_norm": args.color_norm,
        "sr_denoising": has_sr,
        "uv_space_matching": has_uv,
        "fauna_features": fauna_feats is not None,
        "architecture": "lightgbm_pair_classifier + leiden",
        "global_model": "miewid-msv3 (original image space)",
        "global_crop": "torso_60pct",
        "local_branches": local_branches,
        "clustering": "leiden_cpm",
        "tau_core": TAU_CORE,
        "tau_expand": TAU_EXPAND,
        "leiden_resolution": LEIDEN_RESOLUTION,
        "n_images": n,
        "n_identities": n_ids,
        "n_nighttime": n_night,
        "n_folds": args.n_folds,
        "per_fold": fold_results,
        "elapsed_seconds": time.time() - t0,
    }

    summary_path = output_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    logger.info("Saved summary to %s", summary_path)

    pd.DataFrame(fold_results).to_csv(output_dir / "fold_results.csv", index=False)
    logger.info("Done in %.0fs", time.time() - t0)


if __name__ == "__main__":
    main()
