"""Watershed-based scale detection on full images."""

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
    min_area: float = 20.0,
    max_area: float = 5000.0,
    min_distance: int = 5,
) -> list[ScaleDetection]:
    """Detect candidate scale regions via watershed on full image.

    Runs gradient-based watershed segmentation and returns all regions
    within the area bounds. No mask needed — downstream lattice filtering
    separates scales from background.

    Args:
        image: (H, W, 3) uint8 RGB or (H, W) grayscale.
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

    # Gradient magnitude for watershed
    sobel_x = ndimage.sobel(gray_f, axis=1)
    sobel_y = ndimage.sobel(gray_f, axis=0)
    gradient = np.hypot(sobel_x, sobel_y)

    # Local minima as markers
    smoothed = ndimage.gaussian_filter(gray_f, sigma=2.0)
    local_min = ndimage.minimum_filter(smoothed, size=min_distance * 2 + 1)
    markers = smoothed == local_min
    labeled_markers, _ = ndimage.label(markers)

    # Watershed
    labels = watershed(gradient, markers=labeled_markers)

    detections = []
    for label_id in range(1, labels.max() + 1):
        region = labels == label_id
        area = region.sum()

        if area < min_area or area > max_area:
            continue

        ys, xs = np.where(region)
        cy = float(ys.mean())
        cx = float(xs.mean())
        radius = float(np.sqrt(area / np.pi))

        # Extract boundary contour
        eroded = ndimage.binary_erosion(region)
        boundary_mask = region & ~eroded
        by, bx = np.where(boundary_mask)
        boundary = list(zip(bx.astype(float), by.astype(float)))

        detections.append(
            ScaleDetection(
                cx=cx,
                cy=cy,
                area=float(area),
                radius=radius,
                boundary=boundary,
            )
        )

    return detections
