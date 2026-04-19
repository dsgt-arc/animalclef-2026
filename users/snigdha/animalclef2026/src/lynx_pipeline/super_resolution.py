"""
Lynx Pipeline — Super-Resolution Deformation Pre-training.

Idea: take a clean image, apply a degradation that emulates low-light
camera-trap conditions (darken, add noise, JPEG compress), then train
a lightweight model to recover the original image.  The model is evaluated
via Peak Signal-to-Noise Ratio (PSNR) and can serve as:

  1. A **direct image enhancer** — run inference on real camera-trap images
     before feature extraction to improve embedding quality.
  2. A **learned representation** — the encoder's bottleneck features capture
     structure that is invariant to the degradation, useful for re-ID.

This module provides:
  - A simple U-Net-style encoder-decoder for image restoration
  - Degradation pipeline (reuses color_normalization.simulate_low_light)
  - PSNR-based training loop
  - Inference helper for enhancing real images
"""
import logging
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

logger = logging.getLogger(__name__)


# ── PSNR metric ──────────────────────────────────────────────────────────────

def compute_psnr(img_pred: np.ndarray, img_target: np.ndarray, max_val: float = 255.0) -> float:
    """Compute Peak Signal-to-Noise Ratio between two images.

    Args:
        img_pred: predicted/restored image (uint8 or float32).
        img_target: ground-truth clean image.
        max_val: maximum pixel value.

    Returns:
        PSNR in dB (higher is better).
    """
    mse = np.mean((img_pred.astype(np.float64) - img_target.astype(np.float64)) ** 2)
    if mse < 1e-10:
        return float("inf")
    return 10.0 * np.log10(max_val ** 2 / mse)


# ── Degradation dataset ──────────────────────────────────────────────────────

class DegradationPairDataset(Dataset):
    """Creates (degraded, clean) pairs on-the-fly from clean images.

    Each sample applies a random degradation from the camera-trap model:
      - Random brightness reduction  (darkness_factor ~ U[0.15, 0.45])
      - Random Gaussian noise        (sigma ~ U[10, 40])
      - Random JPEG quality           (quality ~ U[30, 70])
    """

    def __init__(
        self,
        image_paths: list[str],
        patch_size: int = 128,
        patches_per_image: int = 4,
    ):
        self.image_paths = image_paths
        self.patch_size = patch_size
        self.patches_per_image = patches_per_image
        self.rng = np.random.default_rng(42)

    def __len__(self) -> int:
        return len(self.image_paths) * self.patches_per_image

    def __getitem__(self, idx: int):
        img_idx = idx // self.patches_per_image

        img = cv2.imread(self.image_paths[img_idx])
        if img is None:
            # Return a blank patch pair as fallback
            blank = np.zeros((self.patch_size, self.patch_size, 3), dtype=np.uint8)
            t = torch.from_numpy(blank).permute(2, 0, 1).float() / 255.0
            return t, t

        h, w = img.shape[:2]
        ps = self.patch_size

        # Ensure the image is at least patch_size
        if h < ps or w < ps:
            img = cv2.resize(img, (max(w, ps), max(h, ps)))
            h, w = img.shape[:2]

        # Random crop
        y = self.rng.integers(0, h - ps + 1)
        x = self.rng.integers(0, w - ps + 1)
        clean_patch = img[y : y + ps, x : x + ps]

        # Apply random degradation
        darkness = self.rng.uniform(0.15, 0.45)
        noise_sigma = self.rng.uniform(10.0, 40.0)
        jpeg_q = int(self.rng.integers(30, 71))

        degraded_patch = self._degrade(clean_patch, darkness, noise_sigma, jpeg_q)

        # Convert to float tensors [0, 1], CHW
        clean_t = torch.from_numpy(clean_patch).permute(2, 0, 1).float() / 255.0
        degraded_t = torch.from_numpy(degraded_patch).permute(2, 0, 1).float() / 255.0

        return degraded_t, clean_t

    @staticmethod
    def _degrade(
        image: np.ndarray,
        darkness_factor: float,
        noise_sigma: float,
        jpeg_quality: int,
    ) -> np.ndarray:
        """Apply camera-trap degradation to a patch."""
        rng = np.random.default_rng()
        img_f = image.astype(np.float32) * darkness_factor
        noise = rng.normal(0, noise_sigma, img_f.shape).astype(np.float32)
        img_f = np.clip(img_f + noise, 0, 255)
        img_u8 = img_f.astype(np.uint8)
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality]
        _, encoded = cv2.imencode(".jpg", img_u8, encode_param)
        return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


# ── Lightweight restoration U-Net ─────────────────────────────────────────────

class _ConvBlock(nn.Module):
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class LightweightRestorationNet(nn.Module):
    """Small U-Net for image restoration / super-resolution.

    Input:  (B, 3, H, W) degraded image
    Output: (B, 3, H, W) restored image
    """

    def __init__(self, base_features: int = 32):
        super().__init__()
        bf = base_features

        # Encoder
        self.enc1 = _ConvBlock(3, bf)
        self.enc2 = _ConvBlock(bf, bf * 2)
        self.enc3 = _ConvBlock(bf * 2, bf * 4)

        # Bottleneck
        self.bottleneck = _ConvBlock(bf * 4, bf * 8)

        # Decoder
        self.up3 = nn.ConvTranspose2d(bf * 8, bf * 4, 2, stride=2)
        self.dec3 = _ConvBlock(bf * 8, bf * 4)
        self.up2 = nn.ConvTranspose2d(bf * 4, bf * 2, 2, stride=2)
        self.dec2 = _ConvBlock(bf * 4, bf * 2)
        self.up1 = nn.ConvTranspose2d(bf * 2, bf, 2, stride=2)
        self.dec1 = _ConvBlock(bf * 2, bf)

        self.final = nn.Conv2d(bf, 3, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))

        # Bottleneck
        b = self.bottleneck(self.pool(e3))

        # Decoder with skip connections
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        return torch.sigmoid(self.final(d1))


# ── Training ──────────────────────────────────────────────────────────────────

def train_restoration_model(
    image_paths: list[str],
    output_path: Path,
    patch_size: int = 128,
    patches_per_image: int = 4,
    epochs: int = 30,
    batch_size: int = 16,
    lr: float = 1e-3,
    device: str = "cuda",
) -> dict:
    """Train the lightweight restoration model on (degraded, clean) pairs.

    Args:
        image_paths: paths to clean training images.
        output_path: where to save the trained checkpoint.
        patch_size: random crop size for training patches.
        patches_per_image: number of random crops per image per epoch.
        epochs: number of training epochs.
        batch_size: training batch size.
        lr: learning rate.
        device: 'cuda' or 'cpu'.

    Returns:
        dict with training stats (final PSNR, loss history).
    """
    dataset = DegradationPairDataset(image_paths, patch_size, patches_per_image)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)

    model = LightweightRestorationNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    loss_history = []

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        for degraded, clean in loader:
            degraded = degraded.to(device)
            clean = clean.to(device)

            pred = model(degraded)
            loss = F.mse_loss(pred, clean)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        scheduler.step()
        avg_loss = epoch_loss / max(n_batches, 1)
        loss_history.append(avg_loss)

        # Compute PSNR on last batch
        with torch.no_grad():
            pred_np = (pred[0].cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
            clean_np = (clean[0].cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
            psnr = compute_psnr(pred_np, clean_np)

        if (epoch + 1) % 5 == 0 or epoch == 0:
            logger.info(
                "  Epoch %d/%d — loss: %.6f, PSNR: %.2f dB",
                epoch + 1, epochs, avg_loss, psnr,
            )

    # Save checkpoint
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_path)
    logger.info("Saved restoration model to %s", output_path)

    return {
        "final_loss": loss_history[-1],
        "final_psnr": psnr,
        "loss_history": loss_history,
    }


# ── Inference ─────────────────────────────────────────────────────────────────

def load_restoration_model(
    checkpoint_path: Path,
    device: str = "cuda",
) -> LightweightRestorationNet:
    """Load a trained restoration model from checkpoint."""
    model = LightweightRestorationNet()
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    model.eval().to(device)
    return model


@torch.no_grad()
def enhance_image(
    model: LightweightRestorationNet,
    image: np.ndarray,
    device: str = "cuda",
    tile_size: int = 256,
    overlap: int = 32,
) -> np.ndarray:
    """Enhance a single image using the trained restoration model.

    Tiles the input to handle arbitrary resolutions.

    Args:
        model: trained LightweightRestorationNet.
        image: BGR uint8 input image.
        device: 'cuda' or 'cpu'.
        tile_size: processing tile size.
        overlap: overlap between tiles for blending.

    Returns:
        Enhanced BGR uint8 image.
    """
    h, w = image.shape[:2]

    # For small images, process in one shot
    if h <= tile_size and w <= tile_size:
        # Pad to multiple of 8 for U-Net
        pad_h = (8 - h % 8) % 8
        pad_w = (8 - w % 8) % 8
        padded = cv2.copyMakeBorder(image, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
        tensor = torch.from_numpy(padded).permute(2, 0, 1).float().unsqueeze(0) / 255.0
        tensor = tensor.to(device)
        out = model(tensor)
        out_np = (out[0].cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
        return out_np[:h, :w]

    # Tiled processing for larger images
    step = tile_size - overlap
    output = np.zeros_like(image, dtype=np.float32)
    weight = np.zeros((h, w, 1), dtype=np.float32)

    for y in range(0, h, step):
        for x in range(0, w, step):
            y_end = min(y + tile_size, h)
            x_end = min(x + tile_size, w)
            y_start = max(0, y_end - tile_size)
            x_start = max(0, x_end - tile_size)

            tile = image[y_start:y_end, x_start:x_end]
            th, tw = tile.shape[:2]

            pad_h = (8 - th % 8) % 8
            pad_w = (8 - tw % 8) % 8
            padded = cv2.copyMakeBorder(tile, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)

            tensor = torch.from_numpy(padded).permute(2, 0, 1).float().unsqueeze(0) / 255.0
            tensor = tensor.to(device)
            out = model(tensor)
            out_np = out[0].cpu().numpy().transpose(1, 2, 0)[:th, :tw] * 255.0

            output[y_start:y_end, x_start:x_end] += out_np
            weight[y_start:y_end, x_start:x_end] += 1.0

    weight = np.maximum(weight, 1.0)
    output = (output / weight).astype(np.uint8)
    return output


def enhance_images_batch(
    model: LightweightRestorationNet,
    image_paths: list[str],
    output_dir: Path,
    device: str = "cuda",
) -> list[str]:
    """Enhance a batch of images, saving results to output_dir.

    Args:
        model: trained restoration model.
        image_paths: input image paths.
        output_dir: directory for enhanced images.
        device: 'cuda' or 'cpu'.

    Returns:
        List of output paths.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_paths = []
    for i, path_str in enumerate(image_paths):
        path = Path(path_str)
        out_path = output_dir / path.name

        if out_path.exists():
            output_paths.append(str(out_path))
            continue

        img = cv2.imread(str(path))
        if img is None:
            logger.warning("Could not read image: %s", path)
            output_paths.append(path_str)
            continue

        enhanced = enhance_image(model, img, device=device)
        cv2.imwrite(str(out_path), enhanced)
        output_paths.append(str(out_path))

        if (i + 1) % 100 == 0:
            logger.info("  Enhanced %d / %d images", i + 1, len(image_paths))

    logger.info("Enhanced %d images → %s", len(output_paths), output_dir)
    return output_paths
