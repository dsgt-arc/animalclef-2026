"""Tiled inference for DINOv3 scale detector."""

from __future__ import annotations


import numpy as np
import torch

from lizard_scales.detect import ScaleDetection, _nms_dedup
from lizard_scales.predict import extract_peaks


def _make_divisible(size: int, divisor: int = 16) -> int:
    """Round up to nearest multiple of divisor."""
    return ((size + divisor - 1) // divisor) * divisor


def _predict_tile(
    model: torch.nn.Module,
    tile: np.ndarray,
    device: str,
    use_tta: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict heatmap and radius map for a single tile.

    Pads tile dimensions to be divisible by 16 (ViT patch size requirement).

    Args:
        model: DINOv3 scale detector model.
        tile: (H, W, 3) uint8 RGB tile.
        device: Device string.
        use_tta: Whether to use test-time augmentation (8-way).

    Returns:
        (heatmap, radius_map) both (H, W) float32.
    """
    h, w = tile.shape[:2]
    # Pad to multiple of 16
    pad_h = _make_divisible(h) - h
    pad_w = _make_divisible(w) - w

    if use_tta:
        heatmaps = []
        radius_maps = []
        for k in range(4):
            for flip in [False, True]:
                aug = np.rot90(tile, k=k).copy()
                if flip:
                    aug = np.fliplr(aug).copy()

                ah, aw = aug.shape[:2]
                ap_h = _make_divisible(ah) - ah
                ap_w = _make_divisible(aw) - aw
                if ap_h > 0 or ap_w > 0:
                    aug = np.pad(aug, ((0, ap_h), (0, ap_w), (0, 0)), mode="reflect")

                t = torch.from_numpy(aug.transpose(2, 0, 1).astype(np.float32) / 255.0)
                t = t.unsqueeze(0).to(device)

                with torch.no_grad():
                    pred = model(t)

                hm = torch.sigmoid(pred[0, 0]).cpu().numpy()[:ah, :aw]
                rm = pred[0, 1].cpu().numpy()[:ah, :aw]

                if flip:
                    hm = np.fliplr(hm).copy()
                    rm = np.fliplr(rm).copy()
                if k > 0:
                    hm = np.rot90(hm, k=-k).copy()
                    rm = np.rot90(rm, k=-k).copy()

                heatmaps.append(hm)
                radius_maps.append(rm)

        return np.mean(heatmaps, axis=0)[:h, :w], np.mean(radius_maps, axis=0)[:h, :w]
    else:
        if pad_h > 0 or pad_w > 0:
            tile = np.pad(tile, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")

        t = torch.from_numpy(tile.transpose(2, 0, 1).astype(np.float32) / 255.0)
        t = t.unsqueeze(0).to(device)

        with torch.no_grad():
            pred = model(t)

        hm = torch.sigmoid(pred[0, 0]).cpu().numpy()[:h, :w]
        rm = pred[0, 1].cpu().numpy()[:h, :w]

        return hm, rm


def predict_tiled(
    model: torch.nn.Module,
    image: np.ndarray,
    mask: np.ndarray | None = None,
    tile_size: int = 512,
    overlap: int = 64,
    edge_margin: int = 32,
    min_distance: int = 5,
    threshold_abs: float = 0.1,
    device: str = "cpu",
    use_tta: bool = True,
    target_width: int | None = None,
) -> list[ScaleDetection]:
    """Run tiled inference on a full image.

    Same interface as lizard_scales.predict.predict_tiled but uses DINOv3 model
    with ViT-compatible padding.
    """
    orig_h, orig_w = image.shape[:2]

    # Resolution normalization
    scale = 1.0
    if target_width is not None and orig_w > 0:
        scale = target_width / orig_w
        if scale != 1.0:
            from PIL import Image as PILImage

            pil_img = PILImage.fromarray(image)
            new_w = int(orig_w * scale)
            new_h = int(orig_h * scale)
            pil_img = pil_img.resize((new_w, new_h), PILImage.BILINEAR)
            image = np.array(pil_img)
            if mask is not None:
                import cv2

                mask = cv2.resize(
                    mask.astype(np.uint8),
                    (new_w, new_h),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)

    h, w = image.shape[:2]
    stride = tile_size - overlap
    all_dets: list[ScaleDetection] = []

    model.eval()

    for y0 in range(0, h, stride):
        for x0 in range(0, w, stride):
            y1 = min(y0 + tile_size, h)
            x1 = min(x0 + tile_size, w)

            if mask is not None:
                tile_mask = mask[y0:y1, x0:x1]
                if not tile_mask.any():
                    continue

            tile = image[y0:y1, x0:x1]
            th, tw = tile.shape[:2]

            # Pad to tile_size (then ViT padding handled inside _predict_tile)
            pad_h = max(0, tile_size - th)
            pad_w = max(0, tile_size - tw)
            if pad_h > 0 or pad_w > 0:
                tile = np.pad(tile, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")

            heatmap, radius_map = _predict_tile(model, tile, device, use_tta)

            # Crop back to actual tile size
            heatmap = heatmap[:th, :tw]
            radius_map = radius_map[:th, :tw]

            dets = extract_peaks(heatmap, radius_map, min_distance, threshold_abs)

            for d in dets:
                if d.cx < edge_margin or d.cx > tw - edge_margin:
                    continue
                if d.cy < edge_margin or d.cy > th - edge_margin:
                    continue

                d.cx += x0
                d.cy += y0

                if mask is not None:
                    ix = int(round(d.cx))
                    iy = int(round(d.cy))
                    if 0 <= iy < h and 0 <= ix < w and not mask[iy, ix]:
                        continue

                all_dets.append(d)

    dets = _nms_dedup(all_dets)

    # Scale back to original coordinates
    if scale != 1.0:
        inv_scale = 1.0 / scale
        for d in dets:
            d.cx *= inv_scale
            d.cy *= inv_scale
            d.radius *= inv_scale
            d.area *= inv_scale**2

    return dets
