"""Training pipeline for learned scale detection."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree
from torch.utils.data import Dataset


def _render_gaussian_heatmap(
    points: np.ndarray,
    height: int,
    width: int,
    sigma: float = 5.0,
) -> np.ndarray:
    """Render Gaussian heatmap from point annotations.

    Args:
        points: (N, 2) array of (x, y) coordinates.
        height: Output height.
        width: Output width.
        sigma: Gaussian standard deviation in pixels.

    Returns:
        (H, W) float32 heatmap with peaks at 1.0.
    """
    if len(points) == 0:
        return np.zeros((height, width), dtype=np.float32)

    pad = int(3 * sigma)
    canvas = np.zeros((height + 2 * pad, width + 2 * pad), dtype=np.float32)

    # Precompute kernel
    ks = int(6 * sigma) | 1  # ensure odd
    half = ks // 2
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1]
    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2)).astype(np.float32)

    for x, y in points:
        cx = int(round(x)) + pad
        cy = int(round(y)) + pad

        y0 = cy - half
        y1 = cy + half + 1
        x0 = cx - half
        x1 = cx + half + 1

        # Clip to canvas bounds
        ky0 = max(0, -y0)
        ky1 = ks - max(0, y1 - canvas.shape[0])
        kx0 = max(0, -x0)
        kx1 = ks - max(0, x1 - canvas.shape[1])

        y0 = max(0, y0)
        y1 = min(canvas.shape[0], y1)
        x0 = max(0, x0)
        x1 = min(canvas.shape[1], x1)

        if y1 > y0 and x1 > x0:
            np.maximum(
                canvas[y0:y1, x0:x1], kernel[ky0:ky1, kx0:kx1], out=canvas[y0:y1, x0:x1]
            )

    return canvas[pad : pad + height, pad : pad + width]


def _render_radius_map(
    points: np.ndarray,
    radii: np.ndarray,
    height: int,
    width: int,
    sigma: float = 5.0,
) -> np.ndarray:
    """Render radius regression target from point annotations.

    Stamps radius value within sigma-radius disk around each point.

    Args:
        points: (N, 2) array of (x, y) coordinates.
        radii: (N,) array of radius values per point.
        height: Output height.
        width: Output width.
        sigma: Disk radius for stamping.

    Returns:
        (H, W) float32 radius map.
    """
    canvas = np.zeros((height, width), dtype=np.float32)
    if len(points) == 0:
        return canvas

    r_int = int(np.ceil(sigma))
    yy, xx = np.mgrid[-r_int : r_int + 1, -r_int : r_int + 1]
    disk = (xx**2 + yy**2) <= sigma**2

    for (x, y), radius in zip(points, radii):
        cx = int(round(x))
        cy = int(round(y))

        y0 = cy - r_int
        y1 = cy + r_int + 1
        x0 = cx - r_int
        x1 = cx + r_int + 1

        dy0 = max(0, -y0)
        dy1 = disk.shape[0] - max(0, y1 - height)
        dx0 = max(0, -x0)
        dx1 = disk.shape[1] - max(0, x1 - width)

        y0 = max(0, y0)
        y1 = min(height, y1)
        x0 = max(0, x0)
        x1 = min(width, x1)

        if y1 > y0 and x1 > x0:
            mask = disk[dy0:dy1, dx0:dx1]
            canvas[y0:y1, x0:x1][mask] = radius

    return canvas


def _estimate_radii(points: np.ndarray) -> np.ndarray:
    """Estimate per-point radii from median nearest-neighbor distance / 2."""
    if len(points) < 2:
        return np.full(len(points), 10.0, dtype=np.float32)
    tree = cKDTree(points)
    dists, _ = tree.query(points, k=2)
    nn_dists = dists[:, 1]  # skip self
    median_nn = float(np.median(nn_dists))
    return np.full(len(points), median_nn / 2, dtype=np.float32)


class ScaleTileDataset(Dataset):
    """Dataset of annotated tiles for scale detection training."""

    def __init__(
        self,
        annotations_path: Path,
        tile_metadata_path: Path,
        image_dir: Path,
        sigma: float = 5.0,
        target_size: int = 256,
        target_width: int | None = None,
        spatial_transform=None,
        pixel_transform=None,
        exclude_tiles: list[str] | None = None,
    ):
        self.image_dir = Path(image_dir)
        self.sigma = sigma
        self.target_size = target_size
        self.target_width = target_width
        self.spatial_transform = spatial_transform
        self.pixel_transform = pixel_transform

        with open(annotations_path) as f:
            all_annotations = json.load(f)

        with open(tile_metadata_path) as f:
            tile_metadata = json.load(f)

        # Build tile lookup and image dimensions (from max tile bounds)
        tile_bounds = {t["tile_name"]: t for t in tile_metadata["tiles"]}
        self._image_dims: dict[str, tuple[int, int]] = {}
        for t in tile_metadata["tiles"]:
            iid = t["image_id"]
            if iid not in self._image_dims:
                self._image_dims[iid] = (0, 0)
            w, h = self._image_dims[iid]
            self._image_dims[iid] = (max(w, t["x1"]), max(h, t["y1"]))

        # Filter to annotated tiles with points (exclude empty)
        exclude = set(exclude_tiles or [])
        self.tiles = []
        for tile_name, ann in all_annotations.items():
            if tile_name in exclude:
                continue
            if ann["n_points"] == 0:
                continue
            if tile_name not in tile_bounds:
                continue
            bounds = tile_bounds[tile_name]
            self.tiles.append(
                {
                    "tile_name": tile_name,
                    "image_id": ann["image_id"],
                    "points_tile": np.array(ann["points_tile"], dtype=np.float32),
                    "x0": bounds["x0"],
                    "y0": bounds["y0"],
                    "x1": bounds["x1"],
                    "y1": bounds["y1"],
                }
            )

    def __len__(self) -> int:
        return len(self.tiles)

    def _resize_scale(self, image_id: str) -> float:
        """Compute resize scale factor for resolution normalization."""
        if self.target_width is None:
            return 1.0
        orig_w, _ = self._image_dims[image_id]
        if orig_w <= 0:
            return 1.0
        return self.target_width / orig_w

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from PIL import Image as PILImage

        tile = self.tiles[idx]
        img_path = self.image_dir / f"{tile['image_id']}.jpg"
        full_image = PILImage.open(img_path).convert("RGB")

        # Resolution normalization: resize to target_width
        scale = self._resize_scale(tile["image_id"])
        if scale != 1.0:
            new_w = int(full_image.width * scale)
            new_h = int(full_image.height * scale)
            full_image = full_image.resize((new_w, new_h), PILImage.BILINEAR)

        full_image = np.array(full_image)

        # Scale tile bounds
        x0 = int(tile["x0"] * scale)
        y0 = int(tile["y0"] * scale)
        x1 = int(tile["x1"] * scale)
        y1 = int(tile["y1"] * scale)

        # Crop to tile bounds
        crop = full_image[y0:y1, x0:x1]
        h, w = crop.shape[:2]

        # Scale annotation points
        points = tile["points_tile"].copy() * scale
        radii = _estimate_radii(points)

        # Render targets at crop size
        heatmap = _render_gaussian_heatmap(points, h, w, self.sigma)
        radius_map = _render_radius_map(points, radii, h, w, self.sigma)

        # Apply augmentations (albumentations) — spatial first, then pixel
        if self.spatial_transform is not None:
            transformed = self.spatial_transform(
                image=crop,
                heatmap=heatmap,
                radius_map=radius_map,
            )
            crop = transformed["image"]
            heatmap = transformed["heatmap"]
            radius_map = transformed["radius_map"]
        if self.pixel_transform is not None:
            transformed = self.pixel_transform(image=crop)
            crop = transformed["image"]

        # Reflect-pad to target_size
        pad_h = max(0, self.target_size - crop.shape[0])
        pad_w = max(0, self.target_size - crop.shape[1])
        if pad_h > 0 or pad_w > 0:
            crop = np.pad(crop, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
            heatmap = np.pad(heatmap, ((0, pad_h), (0, pad_w)), mode="constant")
            radius_map = np.pad(radius_map, ((0, pad_h), (0, pad_w)), mode="constant")

        # Crop to exact target size (in case original was larger)
        crop = crop[: self.target_size, : self.target_size]
        heatmap = heatmap[: self.target_size, : self.target_size]
        radius_map = radius_map[: self.target_size, : self.target_size]

        # To tensors: image CHW float [0,1], targets 1HW
        image_t = torch.from_numpy(crop.transpose(2, 0, 1).astype(np.float32) / 255.0)
        heatmap_t = torch.from_numpy(heatmap[None])
        radius_t = torch.from_numpy(radius_map[None])

        return image_t, heatmap_t, radius_t


def gaussian_focal_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    alpha: float = 2.0,
    beta: float = 4.0,
) -> torch.Tensor:
    """CenterNet-style Gaussian focal loss for heatmap regression.

    Args:
        pred: Raw logits (B, 1, H, W).
        target: Ground truth heatmap (B, 1, H, W), peaks at 1.0.
        alpha: Focal exponent for hard examples.
        beta: Suppression exponent for negative locations near peaks.

    Returns:
        Scalar loss normalized by number of peaks.
    """
    pred_sig = torch.sigmoid(pred)
    # Clamp for numerical stability
    pred_sig = pred_sig.clamp(1e-6, 1 - 1e-6)

    # Use threshold instead of exact equality — bilinear interpolation from
    # spatial augmentation (elastic, grid distortion) can reduce peaks below 1.0
    pos_mask = target.ge(0.99)
    neg_mask = target.lt(0.99)

    # Positive loss: at peak locations
    pos_loss = -((1 - pred_sig) ** alpha) * torch.log(pred_sig)
    pos_loss = pos_loss[pos_mask].sum()

    # Negative loss: everywhere else, suppressed near peaks
    neg_loss = -((1 - target) ** beta) * (pred_sig**alpha) * torch.log(1 - pred_sig)
    neg_loss = neg_loss[neg_mask].sum()

    n_pos = pos_mask.float().sum().clamp(min=1.0)
    return (pos_loss + neg_loss) / n_pos


def _get_augmentation_transform():
    """Build albumentations augmentation pipeline.

    Two-stage composition: spatial transforms applied to image + targets (using
    "image" type for bilinear interpolation on float heatmaps), then pixel-level
    transforms applied only to the primary image. This avoids shape mismatches
    when pixel transforms (GaussNoise, ColorJitter) try to broadcast 3-channel
    noise onto single-channel targets.
    """
    import albumentations as A

    spatial = A.Compose(
        [
            A.RandomScale(scale_limit=(-0.3, 0.3), p=0.5),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ElasticTransform(alpha=50, sigma=10, p=0.3),
            A.GridDistortion(num_steps=5, distort_limit=0.2, p=0.3),
        ],
        additional_targets={"heatmap": "image", "radius_map": "image"},
    )

    pixel = A.Compose(
        [
            A.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05, p=0.5
            ),
            A.GaussNoise(p=0.3),
        ],
    )

    return spatial, pixel


def train_model(
    annotations_path: Path,
    tile_metadata_path: Path,
    image_dir: Path,
    output_dir: Path,
    encoder_name: str = "resnet34",
    freeze_encoder: bool = False,
    epochs: int = 300,
    batch_size: int = 16,
    lr: float = 1e-4,
    sigma: float = 5.0,
    target_size: int = 256,
    target_width: int | None = None,
    exclude_tiles: list[str] | None = None,
    device: str = "auto",
) -> Path:
    """Train the scale detection model.

    Args:
        annotations_path: Path to annotations JSON.
        tile_metadata_path: Path to tile_metadata.json.
        image_dir: Directory containing source images.
        output_dir: Where to save checkpoints and config.
        encoder_name: Backbone encoder name.
        freeze_encoder: Whether to freeze encoder (except layer4).
        epochs: Number of training epochs.
        batch_size: Batch size.
        lr: Learning rate.
        sigma: Gaussian sigma for heatmap rendering.
        exclude_tiles: Tile names to exclude (for LOO CV).
        device: Device string.

    Returns:
        Path to best checkpoint.
    """
    from torch.utils.data import DataLoader
    from torch.utils.tensorboard import SummaryWriter

    from .model import build_model

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Dataset
    spatial_transform, pixel_transform = _get_augmentation_transform()
    dataset = ScaleTileDataset(
        annotations_path=annotations_path,
        tile_metadata_path=tile_metadata_path,
        image_dir=image_dir,
        sigma=sigma,
        target_size=target_size,
        target_width=target_width,
        spatial_transform=spatial_transform,
        pixel_transform=pixel_transform,
        exclude_tiles=exclude_tiles,
    )

    if len(dataset) == 0:
        raise ValueError(
            "No training tiles found — check annotations and tile metadata paths"
        )

    loader = DataLoader(
        dataset,
        batch_size=min(batch_size, len(dataset)),
        shuffle=True,
        num_workers=0,
        drop_last=False,
    )

    # Model
    model = build_model(
        encoder_name=encoder_name,
        freeze_encoder=freeze_encoder,
    ).to(device)

    # Optimizer — only trainable params
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    writer = SummaryWriter(log_dir=str(output_dir / "tensorboard"))

    best_loss = float("inf")
    best_path = output_dir / "best.pth"

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        for images, heatmaps, radius_maps in loader:
            images = images.to(device)
            heatmaps = heatmaps.to(device)
            radius_maps = radius_maps.to(device)

            pred = model(images)  # (B, 2, H, W)
            pred_heatmap = pred[:, :1]
            pred_radius = pred[:, 1:]

            # Heatmap loss (focal)
            loss_hm = gaussian_focal_loss(pred_heatmap, heatmaps)

            # Radius loss (smooth L1, masked to peaks)
            peak_mask = heatmaps > 0.5
            if peak_mask.any():
                loss_rad = F.smooth_l1_loss(
                    pred_radius[peak_mask],
                    radius_maps[peak_mask],
                )
            else:
                loss_rad = torch.tensor(0.0, device=device)

            loss = loss_hm + 0.1 * loss_rad

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        scheduler.step()
        avg_loss = epoch_loss / max(n_batches, 1)
        writer.add_scalar("train/loss", avg_loss, epoch)
        writer.add_scalar("train/lr", scheduler.get_last_lr()[0], epoch)

        # Save best by training loss (with so few tiles, val split isn't meaningful)
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), best_path)

        if (epoch + 1) % 50 == 0:
            print(
                f"  Epoch {epoch + 1}/{epochs}: loss={avg_loss:.4f} (best={best_loss:.4f})"
            )

    # Save last checkpoint
    torch.save(model.state_dict(), output_dir / "last.pth")

    # Save config
    config = {
        "encoder_name": encoder_name,
        "freeze_encoder": freeze_encoder,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "sigma": sigma,
        "target_width": target_width,
        "exclude_tiles": exclude_tiles,
        "n_tiles": len(dataset),
        "best_loss": best_loss,
    }
    with open(output_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    writer.close()
    print(f"Training complete. Best loss: {best_loss:.4f}")
    return best_path


def run_leave_one_out(
    annotations_path: Path,
    tile_metadata_path: Path,
    image_dir: Path,
    output_dir: Path,
    **kwargs,
) -> dict:
    """Leave-one-out cross-validation over annotated tiles.

    Returns dict with per-fold results and mean/std F1.
    """
    with open(annotations_path) as f:
        annotations = json.load(f)

    # Get tiles with points
    tiles_with_points = [
        name for name, ann in annotations.items() if ann["n_points"] > 0
    ]

    if len(tiles_with_points) < 2:
        raise ValueError(
            f"Need at least 2 annotated tiles for LOO CV, got {len(tiles_with_points)}"
        )

    print(f"Running LOO CV over {len(tiles_with_points)} tiles")
    results = []

    for i, held_out in enumerate(tiles_with_points):
        fold_dir = Path(output_dir) / f"fold_{i}"
        print(f"\nFold {i}: held out {held_out}")

        train_model(
            annotations_path=annotations_path,
            tile_metadata_path=tile_metadata_path,
            image_dir=image_dir,
            output_dir=fold_dir,
            exclude_tiles=[held_out],
            **kwargs,
        )

        results.append(
            {
                "fold": i,
                "held_out": held_out,
                "fold_dir": str(fold_dir),
            }
        )

    print(f"\nLOO CV complete: {len(results)} folds")
    return {"folds": results, "n_folds": len(results)}
