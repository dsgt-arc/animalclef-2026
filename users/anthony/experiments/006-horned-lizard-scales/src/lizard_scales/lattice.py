"""Lattice filtering: Delaunay triangulation, connected components, dark/light classification."""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import Delaunay

from .detect import ScaleDetection


def build_lattice(
    detections: list[ScaleDetection],
    max_edge_length: float | None = None,
    area_ratio_max: float = 2.0,
) -> list[tuple[int, int]]:
    """Build neighbor graph via Delaunay triangulation, then filter edges.

    Args:
        detections: candidate scale regions from watershed.
        max_edge_length: maximum edge length in pixels. If None, uses
            3× median inter-centroid distance from Delaunay edges.
        area_ratio_max: maximum area ratio between neighbors to keep edge.

    Returns:
        List of (i, j) index pairs into detections (undirected edges).
    """
    n = len(detections)
    if n < 3:
        return []

    points = np.array([[d.cx, d.cy] for d in detections])
    tri = Delaunay(points)

    # Extract unique edges from triangulation
    raw_edges: set[tuple[int, int]] = set()
    for simplex in tri.simplices:
        for a, b in [(0, 1), (0, 2), (1, 2)]:
            i, j = int(simplex[a]), int(simplex[b])
            raw_edges.add((min(i, j), max(i, j)))

    # Compute edge lengths once
    edge_lengths = {}
    for i, j in raw_edges:
        edge_lengths[(i, j)] = float(
            np.sqrt(
                (points[i][0] - points[j][0]) ** 2 + (points[i][1] - points[j][1]) ** 2
            )
        )

    # Auto-threshold from median edge length
    if max_edge_length is None:
        lengths = list(edge_lengths.values())
        max_edge_length = 3.0 * float(np.median(lengths)) if lengths else 1e9

    # Filter edges by length and area ratio
    edges = []
    for (i, j), dist in edge_lengths.items():
        if dist > max_edge_length:
            continue

        a_i, a_j = detections[i].area, detections[j].area
        if a_i <= 0 or a_j <= 0:
            continue
        ratio = max(a_i, a_j) / min(a_i, a_j)
        if ratio > area_ratio_max:
            continue

        edges.append((i, j))

    return edges


def _build_adjacency(n: int, edges: list[tuple[int, int]]) -> list[list[int]]:
    """Build adjacency list from edge list."""
    adj: list[list[int]] = [[] for _ in range(n)]
    for i, j in edges:
        adj[i].append(j)
        adj[j].append(i)
    return adj


def _bfs_component(start: int, adj: list[list[int]], visited: set[int]) -> list[int]:
    """BFS from start node, returns list of node indices in component."""
    queue = deque([start])
    visited.add(start)
    component = []
    while queue:
        node = queue.popleft()
        component.append(node)
        for neighbor in adj[node]:
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)
    return component


def extract_largest_component(
    detections: list[ScaleDetection],
    edges: list[tuple[int, int]],
) -> tuple[list[ScaleDetection], list[tuple[int, int]]]:
    """Find the largest connected component in the lattice graph.

    Returns:
        (filtered_detections, filtered_edges) — detections and edges
        belonging to the largest connected component, re-indexed.
    """
    n = len(detections)
    if n == 0:
        return [], []

    adj = _build_adjacency(n, edges)

    # Find all components via BFS
    visited: set[int] = set()
    best_component: list[int] = []
    for i in range(n):
        if i not in visited:
            comp = _bfs_component(i, adj, visited)
            if len(comp) > len(best_component):
                best_component = comp

    if not best_component:
        return [], []

    # Re-index
    keep = set(best_component)
    old_to_new = {old: new for new, old in enumerate(sorted(keep))}

    filtered_dets = [detections[i] for i in sorted(keep)]
    filtered_edges = [
        (old_to_new[i], old_to_new[j]) for i, j in edges if i in keep and j in keep
    ]

    return filtered_dets, filtered_edges


def median_filter_detections(
    detections: list[ScaleDetection],
    low_factor: float = 0.3,
    high_factor: float = 3.0,
) -> list[ScaleDetection]:
    """Keep detections within [low_factor, high_factor] × median area.

    This removes huge background regions and tiny noise before lattice building.
    """
    if not detections:
        return []
    areas = np.array([d.area for d in detections])
    median = float(np.median(areas))
    lo, hi = median * low_factor, median * high_factor
    return [d for d in detections if lo <= d.area <= hi]


def classify_dark_light(
    image: np.ndarray,
    detections: list[ScaleDetection],
) -> None:
    """Classify each scale as 'dark' or 'light' based on mean intensity.

    Modifies detections in-place, setting the `label` field.
    Threshold is the median intensity across all scales in the list.
    """
    if not detections:
        return

    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image

    h, w = gray.shape
    intensities = []
    for det in detections:
        # Sample intensity at centroid (fast approximation)
        y, x = int(round(det.cy)), int(round(det.cx))
        y = max(0, min(y, h - 1))
        x = max(0, min(x, w - 1))
        # Average a small patch around centroid for stability
        r = max(1, int(det.radius * 0.5))
        y0, y1 = max(0, y - r), min(h, y + r + 1)
        x0, x1 = max(0, x - r), min(w, x + r + 1)
        intensities.append(float(gray[y0:y1, x0:x1].mean()))

    threshold = float(np.median(intensities))
    for det, intensity in zip(detections, intensities):
        det.label = "dark" if intensity < threshold else "light"


def lattice_to_json(
    image_id: str,
    detections: list[ScaleDetection],
    edges: list[tuple[int, int]],
    image_shape: tuple[int, int],
) -> dict:
    """Serialize lattice to JSON-compatible dict.

    Args:
        image_id: identifier for the image.
        detections: scale detections (with labels set).
        edges: list of (i, j) neighbor pairs.
        image_shape: (height, width).

    Returns:
        Dict matching the JSON output schema.
    """
    areas = [d.area for d in detections]
    return {
        "image_id": image_id,
        "image_height": image_shape[0],
        "image_width": image_shape[1],
        "n_scales": len(detections),
        "scales": [
            {
                "cx": round(d.cx, 2),
                "cy": round(d.cy, 2),
                "area": round(d.area, 1),
                "radius": round(d.radius, 2),
                "label": d.label,
            }
            for d in detections
        ],
        "edges": [list(e) for e in edges],
        "median_area": round(float(np.median(areas)), 1) if areas else 0.0,
    }


def save_lattice(path: Path, data: dict) -> None:
    """Save lattice JSON to file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def load_lattice(path: Path) -> dict:
    """Load lattice JSON from file."""
    with open(path) as f:
        return json.load(f)
