"""Tiled inference for learned scale detection."""

from __future__ import annotations

import numpy as np
import torch
from skimage.feature import peak_local_max

from .detect import ScaleDetection, _nms_dedup


def extract_peaks(
    heatmap: np.ndarray,
    radius_map: np.ndarray,
    min_distance: int = 5,
    threshold_abs: float = 0.1,
) -> list[ScaleDetection]:
    """Extract scale detections from predicted heatmap and radius map.

    Args:
        heatmap: (H, W) float32 confidence map (after sigmoid).
        radius_map: (H, W) float32 predicted radius.
        min_distance: Minimum distance between peaks.
        threshold_abs: Minimum confidence threshold.

    Returns:
        List of ScaleDetection with sub-pixel refined positions.
    """
    coords = peak_local_max(
        heatmap,
        min_distance=min_distance,
        threshold_abs=threshold_abs,
    )

    detections = []
    h, w = heatmap.shape
    for y, x in coords:
        # Sub-pixel refinement via 2D parabola fit on 3x3 neighborhood
        cx, cy = float(x), float(y)
        if 1 <= y < h - 1 and 1 <= x < w - 1:
            dy = (heatmap[y + 1, x] - heatmap[y - 1, x]) / 2
            dx = (heatmap[y, x + 1] - heatmap[y, x - 1]) / 2
            dyy = heatmap[y + 1, x] - 2 * heatmap[y, x] + heatmap[y - 1, x]
            dxx = heatmap[y, x + 1] - 2 * heatmap[y, x] + heatmap[y, x - 1]
            if abs(dxx) > 1e-6:
                cx = x - dx / dxx
            if abs(dyy) > 1e-6:
                cy = y - dy / dyy
            # Clamp to within 0.5px of original
            cx = np.clip(cx, x - 0.5, x + 0.5)
            cy = np.clip(cy, y - 0.5, y + 0.5)

        radius = float(radius_map[y, x])
        radius = max(radius, 1.0)  # clamp minimum radius
        area = float(np.pi * radius**2)

        detections.append(
            ScaleDetection(
                cx=cx,
                cy=cy,
                area=area,
                radius=radius,
            )
        )

    return detections


def _predict_with_tta(
    model: torch.nn.Module,
    tile: np.ndarray,
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict heatmap and radius map with 8-way test-time augmentation.

    Args:
        model: Trained UNet model.
        tile: (H, W, 3) uint8 RGB tile.
        device: Device string.

    Returns:
        (heatmap, radius_map) — both (H, W) float32, heatmap is after sigmoid.
    """
    h, w = tile.shape[:2]
    heatmaps = []
    radius_maps = []

    for k in range(4):  # 4 rotations
        for flip in [False, True]:
            aug = np.rot90(tile, k=k).copy()
            if flip:
                aug = np.fliplr(aug).copy()

            # To tensor
            t = torch.from_numpy(aug.transpose(2, 0, 1).astype(np.float32) / 255.0)
            t = t.unsqueeze(0).to(device)

            with torch.no_grad():
                pred = model(t)

            hm = torch.sigmoid(pred[0, 0]).cpu().numpy()
            rm = pred[0, 1].cpu().numpy()

            # Undo augmentation
            if flip:
                hm = np.fliplr(hm).copy()
                rm = np.fliplr(rm).copy()
            if k > 0:
                hm = np.rot90(hm, k=-k).copy()
                rm = np.rot90(rm, k=-k).copy()

            heatmaps.append(hm)
            radius_maps.append(rm)

    avg_hm = np.mean(heatmaps, axis=0)
    avg_rm = np.mean(radius_maps, axis=0)

    return avg_hm[:h, :w], avg_rm[:h, :w]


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

    Args:
        model: Trained UNet model.
        image: (H, W, 3) uint8 RGB image.
        mask: Optional (H, W) bool mask.
        tile_size: Size of inference tiles.
        overlap: Overlap between tiles.
        edge_margin: Discard peaks within this margin of tile edges.
        min_distance: Minimum distance between peaks.
        threshold_abs: Minimum confidence threshold.
        device: Device string.
        use_tta: Whether to use test-time augmentation.
        target_width: If set, resize image to this width before inference
            and scale detections back to original coordinates.

    Returns:
        Deduplicated list of ScaleDetection in image coordinates.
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

            # Skip tiles with no mask coverage
            if mask is not None:
                tile_mask = mask[y0:y1, x0:x1]
                if not tile_mask.any():
                    continue

            tile = image[y0:y1, x0:x1]
            th, tw = tile.shape[:2]

            # Pad to tile_size if needed
            pad_h = max(0, tile_size - th)
            pad_w = max(0, tile_size - tw)
            if pad_h > 0 or pad_w > 0:
                tile = np.pad(tile, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")

            if use_tta:
                heatmap, radius_map = _predict_with_tta(model, tile, device)
            else:
                t = torch.from_numpy(tile.transpose(2, 0, 1).astype(np.float32) / 255.0)
                t = t.unsqueeze(0).to(device)
                with torch.no_grad():
                    pred = model(t)
                heatmap = torch.sigmoid(pred[0, 0]).cpu().numpy()
                radius_map = pred[0, 1].cpu().numpy()

            # Crop back to actual tile size
            heatmap = heatmap[:th, :tw]
            radius_map = radius_map[:th, :tw]

            # Extract peaks
            dets = extract_peaks(heatmap, radius_map, min_distance, threshold_abs)

            # Filter edge margin and offset to image coords
            for d in dets:
                # Discard near tile edges (UNet boundary artifacts)
                if d.cx < edge_margin or d.cx > tw - edge_margin:
                    continue
                if d.cy < edge_margin or d.cy > th - edge_margin:
                    continue

                d.cx += x0
                d.cy += y0

                # Filter by mask
                if mask is not None:
                    ix = int(round(d.cx))
                    iy = int(round(d.cy))
                    if 0 <= iy < h and 0 <= ix < w and not mask[iy, ix]:
                        continue

                all_dets.append(d)

    dets = _nms_dedup(all_dets)

    # Scale detections back to original image coordinates
    if scale != 1.0:
        inv_scale = 1.0 / scale
        for d in dets:
            d.cx *= inv_scale
            d.cy *= inv_scale
            d.radius *= inv_scale
            d.area *= inv_scale**2

    return dets
