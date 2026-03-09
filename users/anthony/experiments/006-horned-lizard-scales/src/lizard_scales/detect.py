"""Watershed-based scale detection on full images."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage
from skimage.segmentation import watershed


@dataclass
class ScaleDetection:
    """A single detected scale region."""

    cx: float  # centroid x
    cy: float  # centroid y
    area: float  # region area in pixels
    radius: float  # approximate radius (sqrt(area/pi))
    label: str = "unknown"  # "dark", "light", or "unknown"
    boundary: list[tuple[float, float]] = field(default_factory=list)


def detect_watershed(
    image: np.ndarray,
    mask: np.ndarray | None = None,
    min_area: float = 20.0,
    max_area: float = 5000.0,
    min_distance: int = 5,
) -> list[ScaleDetection]:
    """Detect candidate scale regions via watershed.

    Args:
        image: (H, W, 3) uint8 RGB or (H, W) grayscale.
        mask: optional (H, W) bool mask. If provided, only detect within masked region.
        min_area: minimum region area to keep.
        max_area: maximum region area to keep.
        min_distance: minimum distance between local minima markers.

    Returns:
        List of ScaleDetection with centroids, areas, and boundaries.
    """
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image.copy()

    gray_f = gray.astype(np.float64)

    # Gradient magnitude for watershed — compute before masking to avoid
    # spurious high-gradient edges at mask boundaries
    sobel_x = ndimage.sobel(gray_f, axis=1)
    sobel_y = ndimage.sobel(gray_f, axis=0)
    gradient = np.hypot(sobel_x, sobel_y)
    if mask is not None:
        gradient[~mask] = 0
        gray_f[~mask] = 0

    # Local minima as markers
    smoothed = ndimage.gaussian_filter(gray_f, sigma=2.0)
    local_min = ndimage.minimum_filter(smoothed, size=min_distance * 2 + 1)
    markers = smoothed == local_min
    if mask is not None:
        markers &= mask
    labeled_markers, _ = ndimage.label(markers)

    # Watershed
    ws_mask = mask if mask is not None else None
    labels = watershed(gradient, markers=labeled_markers, mask=ws_mask)

    detections = []
    for label_id in range(1, labels.max() + 1):
        region = labels == label_id
        area = region.sum()

        if area < min_area or area > max_area:
            continue

        ys, xs = np.where(region)
        cy = float(ys.mean())
        cx = float(xs.mean())

        # Skip if centroid is outside mask
        if mask is not None and not mask[int(cy), int(cx)]:
            continue

        radius = float(np.sqrt(area / np.pi))

        detections.append(
            ScaleDetection(
                cx=cx,
                cy=cy,
                area=float(area),
                radius=radius,
            )
        )

    return detections


def _nms_dedup(
    detections: list[ScaleDetection], overlap_radius: float = 8.0
) -> list[ScaleDetection]:
    """Merge detections within overlap_radius by centroid proximity.

    Keeps the detection with the larger area when two overlap.
    Uses KDTree for O(n log n) performance instead of O(n²).
    """
    if not detections:
        return []

    from scipy.spatial import cKDTree

    # Sort by area descending so larger detections are kept first
    sorted_dets = sorted(detections, key=lambda d: d.area, reverse=True)
    points = np.array([[d.cx, d.cy] for d in sorted_dets])
    tree = cKDTree(points)

    suppressed = set()
    kept: list[ScaleDetection] = []

    for idx in range(len(sorted_dets)):
        if idx in suppressed:
            continue
        kept.append(sorted_dets[idx])
        # Suppress all nearby smaller detections
        neighbors = tree.query_ball_point(points[idx], overlap_radius)
        for n_idx in neighbors:
            if n_idx > idx:  # only suppress later (smaller) detections
                suppressed.add(n_idx)

    return kept


def detect_watershed_tiled(
    image: np.ndarray,
    mask: np.ndarray | None = None,
    tile_size: int = 512,
    overlap: int = 64,
    min_area: float = 20.0,
    max_area: float = 5000.0,
    min_distance: int = 5,
) -> list[ScaleDetection]:
    """Run watershed on overlapping tiles, then deduplicate.

    For large images, running watershed on the full image is too slow.
    This splits the image into tiles with overlap, runs watershed per tile,
    offsets detections to image coordinates, and deduplicates via NMS.

    Args:
        image: (H, W, 3) uint8 RGB or (H, W) grayscale.
        mask: optional (H, W) bool mask. Tiles with no mask coverage are skipped.
        tile_size: size of each tile in pixels.
        overlap: overlap between adjacent tiles in pixels.
        min_area: minimum region area to keep.
        max_area: maximum region area to keep.
        min_distance: minimum distance between local minima markers.

    Returns:
        Deduplicated list of ScaleDetection in image coordinates.
    """
    h, w = image.shape[:2]

    # If image fits in one tile, just run directly
    if h <= tile_size and w <= tile_size:
        return detect_watershed(image, mask, min_area, max_area, min_distance)

    stride = tile_size - overlap
    all_dets: list[ScaleDetection] = []

    for y0 in range(0, h, stride):
        for x0 in range(0, w, stride):
            y1 = min(y0 + tile_size, h)
            x1 = min(x0 + tile_size, w)

            # Skip tiles with no mask coverage
            tile_mask = None
            if mask is not None:
                tile_mask = mask[y0:y1, x0:x1]
                if not tile_mask.any():
                    continue

            tile = image[y0:y1, x0:x1]
            tile_dets = detect_watershed(
                tile, tile_mask, min_area, max_area, min_distance
            )

            # Offset to image coordinates
            for d in tile_dets:
                d.cx += x0
                d.cy += y0
                d.boundary = [(bx + x0, by + y0) for bx, by in d.boundary]

            all_dets.extend(tile_dets)

    # Deduplicate detections from overlapping tiles
    return _nms_dedup(all_dets)
