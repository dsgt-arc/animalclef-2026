"""Training pipeline for DINOv3 + OT loss scale detector."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from lizard_scales.train import (
    ScaleTileDataset,
    _estimate_radii,
    _render_gaussian_heatmap,
    _render_radius_map,
)


class ScaleTileDatasetWithPoints(Dataset):
    """Wraps ScaleTileDataset to also return raw point coords and count for OT loss.

    Returns (image, heatmap, radius_map, points, count) where:
    - image: (3, H, W) float32 [0, 1]
    - heatmap: (1, H, W) float32
    - radius_map: (1, H, W) float32
    - points: (N, 2) float32 point coordinates in tile space
    - count: scalar float32 number of points
    """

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

        tile_bounds = {t["tile_name"]: t for t in tile_metadata["tiles"]}
        self._image_dims: dict[str, tuple[int, int]] = {}
        for t in tile_metadata["tiles"]:
            iid = t["image_id"]
            if iid not in self._image_dims:
                self._image_dims[iid] = (0, 0)
            w, h = self._image_dims[iid]
            self._image_dims[iid] = (max(w, t["x1"]), max(h, t["y1"]))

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
        if self.target_width is None:
            return 1.0
        orig_w, _ = self._image_dims[image_id]
        if orig_w <= 0:
            return 1.0
        return self.target_width / orig_w

    def __getitem__(self, idx: int):
        from PIL import Image as PILImage

        tile = self.tiles[idx]
        img_path = self.image_dir / f"{tile['image_id']}.jpg"
        full_image = PILImage.open(img_path).convert("RGB")

        scale = self._resize_scale(tile["image_id"])
        if scale != 1.0:
            new_w = int(full_image.width * scale)
            new_h = int(full_image.height * scale)
            full_image = full_image.resize((new_w, new_h), PILImage.BILINEAR)

        full_image = np.array(full_image)

        x0 = int(tile["x0"] * scale)
        y0 = int(tile["y0"] * scale)
        x1 = int(tile["x1"] * scale)
        y1 = int(tile["y1"] * scale)

        crop = full_image[y0:y1, x0:x1]
        h, w = crop.shape[:2]

        points = tile["points_tile"].copy() * scale
        # Clamp points to tile bounds (floating point scaling can push coords
        # just past the edge, which albumentations keypoint validation rejects)
        points[:, 0] = np.clip(points[:, 0], 0, w - 1)
        points[:, 1] = np.clip(points[:, 1], 0, h - 1)
        radii = _estimate_radii(points)

        heatmap = _render_gaussian_heatmap(points, h, w, self.sigma)
        radius_map = _render_radius_map(points, radii, h, w, self.sigma)

        if self.spatial_transform is not None:
            transformed = self.spatial_transform(
                image=crop,
                heatmap=heatmap,
                radius_map=radius_map,
                keypoints=points.tolist(),
            )
            crop = transformed["image"]
            heatmap = transformed["heatmap"]
            radius_map = transformed["radius_map"]
            # Use albumentations-tracked keypoint positions (handles flips,
            # rotations, elastic/grid distortion — not just scale)
            aug_kps = transformed["keypoints"]
            if len(aug_kps) > 0:
                points = np.array(aug_kps, dtype=np.float32)
            else:
                points = np.empty((0, 2), dtype=np.float32)
            h, w = crop.shape[:2]

        if self.pixel_transform is not None:
            transformed = self.pixel_transform(image=crop)
            crop = transformed["image"]

        # Pad/crop to target_size
        pad_h = max(0, self.target_size - crop.shape[0])
        pad_w = max(0, self.target_size - crop.shape[1])
        if pad_h > 0 or pad_w > 0:
            crop = np.pad(crop, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
            heatmap = np.pad(heatmap, ((0, pad_h), (0, pad_w)), mode="constant")
            radius_map = np.pad(radius_map, ((0, pad_h), (0, pad_w)), mode="constant")

        crop = crop[: self.target_size, : self.target_size]
        heatmap = heatmap[: self.target_size, : self.target_size]
        radius_map = radius_map[: self.target_size, : self.target_size]

        # Filter points to within target_size bounds
        mask = (
            (points[:, 0] >= 0)
            & (points[:, 0] < self.target_size)
            & (points[:, 1] >= 0)
            & (points[:, 1] < self.target_size)
        )
        points = points[mask]

        image_t = torch.from_numpy(crop.transpose(2, 0, 1).astype(np.float32) / 255.0)
        heatmap_t = torch.from_numpy(heatmap[None])
        radius_t = torch.from_numpy(radius_map[None])
        points_t = torch.from_numpy(points)
        count_t = torch.tensor(float(len(points)), dtype=torch.float32)

        return image_t, heatmap_t, radius_t, points_t, count_t


def _collate_fn(batch):
    """Custom collate that handles variable-length point lists."""
    images, heatmaps, radius_maps, points_list, counts = zip(*batch)
    return (
        torch.stack(images),
        torch.stack(heatmaps),
        torch.stack(radius_maps),
        list(points_list),  # keep as list of variable-length tensors
        torch.stack(counts),
    )


def _make_divisible(size: int, divisor: int = 16) -> int:
    """Round up to nearest multiple of divisor."""
    return ((size + divisor - 1) // divisor) * divisor


def _get_augmentation_transform(with_keypoints: bool = False):
    """Build albumentations augmentation pipeline.

    Args:
        with_keypoints: If True, configure spatial transform to also track
            keypoint coordinates (required for OT loss point targets).
    """
    import albumentations as A

    keypoint_params = (
        A.KeypointParams(format="xy", remove_invisible=True) if with_keypoints else None
    )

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
        keypoint_params=keypoint_params,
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
    model_type: str = "dinov3",
    pretrained: str = "facebook/dinov3-vitb16-pretrain-lvd1689m",
    loss_type: str = "ot",
    epochs: int = 300,
    batch_size: int = 16,
    lr: float = 1e-4,
    sigma: float = 5.0,
    target_size: int = 256,
    target_width: int | None = None,
    lambda_ot: float = 0.1,
    lambda_tv: float = 0.01,
    ot_blur: float = 5.0,
    exclude_tiles: list[str] | None = None,
    device: str = "auto",
) -> Path:
    """Train the DINOv3 scale detection model.

    Args:
        annotations_path: Path to annotations JSON.
        tile_metadata_path: Path to tile_metadata.json.
        image_dir: Directory containing source images.
        output_dir: Where to save checkpoints and config.
        pretrained: HuggingFace model ID for DINOv3 backbone.
        loss_type: "ot" for OT counting loss, "focal" for Gaussian focal loss.
        epochs: Number of training epochs.
        batch_size: Batch size.
        lr: Learning rate.
        sigma: Gaussian sigma for heatmap rendering.
        target_size: Pad/crop tiles to this size (must be divisible by 16).
        target_width: Resolution normalization width.
        lambda_ot: Weight for OT loss component.
        lambda_tv: Weight for TV regularization.
        ot_blur: Blur parameter for Sinkhorn divergence.
        exclude_tiles: Tile names to exclude.
        device: Device string.

    Returns:
        Path to best checkpoint.
    """
    from torch.utils.data import DataLoader
    from torch.utils.tensorboard import SummaryWriter

    from .loss import (
        UncertaintyWeightedLoss,
        focal_count_loss,
        ot_counting_loss,
        total_variation,
    )
    from .model import build_model

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # Ensure target_size is divisible by 16 for ViT patch size
    if model_type == "dinov3":
        target_size = _make_divisible(target_size, 16)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Dataset — OT loss needs keypoint tracking through augmentations
    spatial_transform, pixel_transform = _get_augmentation_transform(
        with_keypoints=(loss_type == "ot"),
    )

    if loss_type == "ot":
        dataset = ScaleTileDatasetWithPoints(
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
        collate = _collate_fn
    else:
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
        collate = None

    if len(dataset) == 0:
        raise ValueError(
            "No training tiles found -- check annotations and tile metadata paths"
        )

    loader = DataLoader(
        dataset,
        batch_size=min(batch_size, len(dataset)),
        shuffle=True,
        num_workers=min(4, len(dataset)),
        persistent_workers=True,
        drop_last=False,
        collate_fn=collate,
    )

    # Build model
    if model_type == "unet":
        from lizard_scales.model import build_model as build_unet

        model = build_unet().to(device)
    else:
        model = build_model(pretrained=pretrained).to(device)

    params = [p for p in model.parameters() if p.requires_grad]

    # Uncertainty-weighted loss for focal-count-auto
    uncertainty_module = None
    if loss_type == "focal-count-auto":
        uncertainty_module = UncertaintyWeightedLoss(
            ["focal", "count", "tv", "radius"]
        ).to(device)
        optimizer = torch.optim.AdamW(
            [
                {"params": list(params)},
                {"params": list(uncertainty_module.parameters()), "weight_decay": 0.0},
            ],
            lr=lr,
            weight_decay=1e-4,
        )
    else:
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    writer = SummaryWriter(log_dir=str(output_dir / "tensorboard"))

    best_loss = float("inf")
    best_path = output_dir / "best.pth"

    # Import focal loss for fallback mode
    from lizard_scales.train import gaussian_focal_loss

    for epoch in range(epochs):
        model.train()
        # Keep encoder in eval mode for frozen DINOv3 (frozen BN stats)
        if model_type == "dinov3":
            model.encoder.eval()

        epoch_loss = 0.0
        epoch_components: dict[str, float] = {}
        n_batches = 0

        for batch in loader:
            if loss_type == "ot":
                images, heatmaps, radius_maps, points_list, counts = batch
                images = images.to(device)
                heatmaps = heatmaps.to(device)
                radius_maps = radius_maps.to(device)

                pred = model(images)
                pred_density = pred[:, :1]
                pred_radius = pred[:, 1:]

                loss, loss_dict = ot_counting_loss(
                    pred_density,
                    points_list,
                    counts,
                    lambda_ot=lambda_ot,
                    lambda_tv=lambda_tv,
                    ot_blur=ot_blur,
                )
                for key, val in loss_dict.items():
                    epoch_components[key] = epoch_components.get(key, 0.0) + val

                # Add radius loss at peaks
                peak_mask = heatmaps > 0.5
                if peak_mask.any():
                    loss_rad = F.smooth_l1_loss(
                        pred_radius[peak_mask], radius_maps[peak_mask]
                    )
                    loss = loss + 0.1 * loss_rad
            elif loss_type == "focal-count":
                images, heatmaps, radius_maps = batch
                images = images.to(device)
                heatmaps = heatmaps.to(device)
                radius_maps = radius_maps.to(device)

                pred = model(images)
                pred_heatmap = pred[:, :1]
                pred_radius = pred[:, 1:]

                loss, loss_dict = focal_count_loss(
                    pred_heatmap,
                    heatmaps,
                    lambda_count=lambda_ot,  # reuse lambda_ot as count weight
                    lambda_tv=lambda_tv,
                )
                for key, val in loss_dict.items():
                    epoch_components[key] = epoch_components.get(key, 0.0) + val

                peak_mask = heatmaps > 0.5
                if peak_mask.any():
                    loss_rad = F.smooth_l1_loss(
                        pred_radius[peak_mask], radius_maps[peak_mask]
                    )
                    loss = loss + 0.1 * loss_rad
            elif loss_type == "focal-count-auto":
                images, heatmaps, radius_maps = batch
                images = images.to(device)
                heatmaps = heatmaps.to(device)
                radius_maps = radius_maps.to(device)

                pred = model(images)
                pred_heatmap = pred[:, :1]
                pred_radius = pred[:, 1:]

                # Compute individual loss terms as tensors
                loss_focal = gaussian_focal_loss(pred_heatmap, heatmaps)

                pred_sig = torch.sigmoid(pred_heatmap).clamp(1e-4, 1 - 1e-4)
                pred_sum = pred_sig.view(pred.shape[0], -1).sum(dim=1)
                target_sum = heatmaps.view(heatmaps.shape[0], -1).sum(dim=1)
                loss_count = F.l1_loss(pred_sum, target_sum)

                B, _, H, W = pred_heatmap.shape
                loss_tv = total_variation(pred_sig) / (B * H * W)

                peak_mask = heatmaps > 0.5
                if peak_mask.any():
                    loss_radius = F.smooth_l1_loss(
                        pred_radius[peak_mask], radius_maps[peak_mask]
                    )
                else:
                    loss_radius = torch.tensor(0.0, device=device)

                loss, loss_dict = uncertainty_module(
                    {
                        "focal": loss_focal,
                        "count": loss_count,
                        "tv": loss_tv,
                        "radius": loss_radius,
                    }
                )
                for key, val in loss_dict.items():
                    epoch_components[key] = epoch_components.get(key, 0.0) + val
            else:
                images, heatmaps, radius_maps = batch
                images = images.to(device)
                heatmaps = heatmaps.to(device)
                radius_maps = radius_maps.to(device)

                pred = model(images)
                pred_heatmap = pred[:, :1]
                pred_radius = pred[:, 1:]

                loss = gaussian_focal_loss(pred_heatmap, heatmaps)
                peak_mask = heatmaps > 0.5
                if peak_mask.any():
                    loss_rad = F.smooth_l1_loss(
                        pred_radius[peak_mask], radius_maps[peak_mask]
                    )
                    loss = loss + 0.1 * loss_rad

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        scheduler.step()
        avg_loss = epoch_loss / max(n_batches, 1)
        writer.add_scalar("train/loss", avg_loss, epoch)
        writer.add_scalar("train/lr", scheduler.get_last_lr()[0], epoch)

        for key in epoch_components:
            writer.add_scalar(
                f"train/{key}", epoch_components[key] / max(n_batches, 1), epoch
            )

        if avg_loss < best_loss:
            best_loss = avg_loss
            if model_type == "unet":
                torch.save(model.state_dict(), best_path)
            else:
                # Save only decoder weights (encoder is frozen pretrained)
                decoder_state = {
                    k: v
                    for k, v in model.state_dict().items()
                    if not k.startswith("encoder.")
                }
                torch.save(decoder_state, best_path)
            if uncertainty_module is not None:
                torch.save(
                    uncertainty_module.state_dict(), output_dir / "uncertainty.pth"
                )

        if (epoch + 1) % 50 == 0:
            print(
                f"  Epoch {epoch + 1}/{epochs}: loss={avg_loss:.4f} (best={best_loss:.4f})",
                flush=True,
            )

    # Save last checkpoint
    if model_type == "unet":
        torch.save(model.state_dict(), output_dir / "last.pth")
    else:
        decoder_state = {
            k: v for k, v in model.state_dict().items() if not k.startswith("encoder.")
        }
        torch.save(decoder_state, output_dir / "last.pth")
    if uncertainty_module is not None:
        torch.save(uncertainty_module.state_dict(), output_dir / "uncertainty_last.pth")

    config = {
        "model_type": model_type,
        "pretrained": pretrained,
        "loss_type": loss_type,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "sigma": sigma,
        "target_size": target_size,
        "target_width": target_width,
        "lambda_ot": lambda_ot,
        "lambda_tv": lambda_tv,
        "ot_blur": ot_blur,
        "exclude_tiles": exclude_tiles,
        "n_tiles": len(dataset),
        "best_loss": best_loss,
    }
    with open(output_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    writer.close()
    print(f"Training complete. Best loss: {best_loss:.4f}")
    return best_path
