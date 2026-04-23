"""
turtle_uv_mapping.py
====================
SeaTurtleID2022 UV Mapping Feature Module — AnimalCLEF 2026 Pipeline

This module is a self-contained feature addition to animalclef-2026-pipeline.py
that, given SeaTurtleID2022 dataset images:

  1. Removes the background (GrabCut + DPT depth-guided refinement) to isolate
     the turtle foreground at pixel precision.
  2. Estimates per-pixel monocular depth using Intel DPT-Large (transformers).
  3. Builds a UV-textured 3-D point-cloud mesh in consistent pixel-scale units
     so that the 3-D model dimensions exactly match the 2-D image (1:1 scale).
  4. Renders the mesh to a synthetic 2-D image via an orthographic z-buffer
     rasteriser with an 18 ° yaw + 8 ° pitch camera tilt that reveals surface
     curvature while preserving 1:1 apparent size.
  5. Exports the raw interactive 3-D point cloud as a .ply file.
  6. Evaluates render quality with five complementary metrics:
       • SSIM         — global structural similarity on foreground pixels
       • PSNR (dB)    — peak signal-to-noise ratio on foreground pixels
       • FgCoverage   — fraction of turtle mask pixels painted in the render
       • EdgeSSIM     — SSIM on Canny edge maps (structural fidelity)
       • ColourMAE    — mean absolute error in CIE-LAB colour space
  7. Writes a metrics table (uv_metrics.csv) and a 6-image side-by-side
     comparison figure (comparison_6.png) to the output directory.

Integration with the main pipeline
-----------------------------------
    from turtle_uv_mapping import run_uv_mapping_pipeline

    metrics_df, fig_path = run_uv_mapping_pipeline(
        root_dir    = ROOT_DIR,
        metadata_df = meta,       # the pipeline's ``meta`` DataFrame
        output_dir  = "uv_outputs",
        n_images    = 100,        # None = all SeaTurtleID2022 images
        split       = "train",
    )

Standalone CLI
--------------
    python turtle_uv_mapping.py \
        --root-dir /path/to/animalclef2026 \
        --output-dir ./uv_outputs \
        --n-images 50 \
        --split train

Environment
-----------
All dependencies are already declared in pyproject.toml.
No additional packages are required.
"""

from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile
from tqdm.auto import tqdm
from transformers import DPTForDepthEstimation, DPTImageProcessor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

ImageFile.LOAD_TRUNCATED_IMAGES = True


# ─────────────────────────────────────────────────────────────────────────────
# Module-level constants
# ─────────────────────────────────────────────────────────────────────────────

SPECIES_NAME        : str   = "SeaTurtleID2022"
DEPTH_MODEL_NAME    : str   = "Intel/dpt-large"

# Camera angles for the 3-D render (orthographic, centroid-pivot)
RENDER_YAW_DEG      : float = 18.0    # degrees  — rotates left/right surface into view
RENDER_PITCH_DEG    : float =  8.0    # degrees  — tilts top/bottom surface into view

# GrabCut background removal
GRABCUT_ITERS       : int   = 5
GRABCUT_MARGIN      : float = 0.07    # border fraction kept as "sure background"
DEPTH_FG_PERCENTILE : int   = 50      # depth pctile threshold for FG refinement

# Renderer
POINT_RADIUS        : int   = 2       # splat radius (px) — 2 gives dense coverage
Z_DEPTH_FRACTION    : float = 0.18    # Z range as fraction of max(H, W) — 3-D relief
BG_COLOR            : Tuple[int, int, int] = (18, 18, 22)   # near-black background

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─────────────────────────────────────────────────────────────────────────────
# 1 · Depth model — process-level singleton
# ─────────────────────────────────────────────────────────────────────────────

_DEPTH_MODEL : Optional[DPTForDepthEstimation] = None
_DEPTH_PROC  : Optional[DPTImageProcessor]     = None


def get_depth_model() -> Tuple[DPTForDepthEstimation, DPTImageProcessor]:
    """Load (once) and return the DPT depth estimation model + processor."""
    global _DEPTH_MODEL, _DEPTH_PROC
    if _DEPTH_MODEL is None:
        print(f"[UV] Loading depth model '{DEPTH_MODEL_NAME}' on {DEVICE} …")
        _DEPTH_PROC  = DPTImageProcessor.from_pretrained(DEPTH_MODEL_NAME)
        _DEPTH_MODEL = (
            DPTForDepthEstimation
            .from_pretrained(DEPTH_MODEL_NAME)
            .to(DEVICE)
            .eval()
        )
        print("[UV] Depth model ready.")
    return _DEPTH_MODEL, _DEPTH_PROC


def release_depth_model() -> None:
    """Free the depth model from GPU/CPU memory (call after pipeline finishes)."""
    global _DEPTH_MODEL, _DEPTH_PROC
    _DEPTH_MODEL = None
    _DEPTH_PROC  = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ─────────────────────────────────────────────────────────────────────────────
# 2 · Background removal
# ─────────────────────────────────────────────────────────────────────────────

def remove_background(
    image_bgr : np.ndarray,
    depth_map : Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Isolate the turtle foreground from the image background.

    Algorithm
    ---------
    a) OpenCV GrabCut initialised with a centre-biased rectangle
       (the turtle is assumed to occupy most of the central image area,
       which is consistent with the SeaTurtleID2022 dataset).
    b) Depth-guided refinement: pixels whose inverse-depth (from DPT)
       exceeds the ``DEPTH_FG_PERCENTILE``-th percentile within the
       GrabCut foreground region are merged in (DPT assigns larger
       values to objects *closer* to the camera).
    c) Morphological close → open to fill holes and remove speckling.
    d) Largest connected component kept to discard isolated noise patches.

    Parameters
    ----------
    image_bgr : (H, W, 3) uint8   BGR image (OpenCV convention)
    depth_map : (H, W)    float32 DPT inverse-depth (optional but recommended)

    Returns
    -------
    mask      : (H, W) uint8   foreground mask  (255 = turtle, 0 = background)
    image_bgra: (H, W, 4) uint8 original image with alpha channel = mask
    """
    h, w = image_bgr.shape[:2]
    my = max(4, int(h * GRABCUT_MARGIN))
    mx = max(4, int(w * GRABCUT_MARGIN))
    rect = (mx, my, max(1, w - 2 * mx), max(1, h - 2 * my))

    bgd_mdl = np.zeros((1, 65), np.float64)
    fgd_mdl = np.zeros((1, 65), np.float64)
    gc_mask = np.zeros((h, w), np.uint8)
    cv2.grabCut(image_bgr, gc_mask, rect, bgd_mdl, fgd_mdl,
                GRABCUT_ITERS, cv2.GC_INIT_WITH_RECT)
    fg = np.where(
        (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 1, 0
    ).astype(np.uint8)

    # ── Depth-guided refinement ──────────────────────────────────────────────
    if depth_map is not None and fg.any():
        # Pixels in the GrabCut FG region that are "closer" than the median
        fg_depth_vals = depth_map[fg == 1]
        thresh = np.percentile(fg_depth_vals, DEPTH_FG_PERCENTILE)
        depth_vote = (depth_map >= thresh).astype(np.uint8)
        fg = np.clip(fg + depth_vote, 0, 1).astype(np.uint8)

    # ── Morphological cleanup ────────────────────────────────────────────────
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel, iterations=2)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN,  kernel, iterations=1)

    # ── Keep largest connected component ─────────────────────────────────────
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        fg, connectivity=8
    )
    if n_labels > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        fg = (labels == largest).astype(np.uint8)

    mask = (fg * 255).astype(np.uint8)
    b, g, r = cv2.split(image_bgr)
    image_bgra = cv2.merge([b, g, r, mask])
    return mask, image_bgra


# ─────────────────────────────────────────────────────────────────────────────
# 3 · Monocular depth estimation
# ─────────────────────────────────────────────────────────────────────────────

@torch.inference_mode()
def estimate_depth(image_pil: Image.Image) -> np.ndarray:
    """
    Estimate per-pixel inverse depth with Intel DPT-Large.

    The output is bilinearly upsampled to the original image resolution.
    Larger values = closer to the camera (DPT convention).

    Returns
    -------
    depth_map : (H, W) float32
    """
    model, proc = get_depth_model()
    inputs = proc(images=image_pil, return_tensors="pt").to(DEVICE)
    outputs = model(**inputs)
    raw = outputs.predicted_depth      # (1, H', W')
    depth_up = F.interpolate(
        raw.unsqueeze(1).float(),
        size=(image_pil.height, image_pil.width),
        mode="bicubic",
        align_corners=False,
    ).squeeze().cpu().numpy().astype(np.float32)
    return depth_up


# ─────────────────────────────────────────────────────────────────────────────
# 4 · UV mesh builder
# ─────────────────────────────────────────────────────────────────────────────

def build_uv_mesh(
    image_rgb : np.ndarray,
    depth_map : np.ndarray,
    mask      : np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Build a UV-textured 3-D point-cloud mesh from the masked image + depth.

    Coordinate system (pixel units, centred at image centre)
    --------------------------------------------------------
    X : horizontal pixel offset from centre  (rightward +)
    Y : vertical pixel offset from centre    (downward  +)
    Z : depth = depth_norm × max(H,W) × Z_DEPTH_FRACTION
        so that Z range is roughly 18 % of the largest image dimension,
        giving realistic 3-D surface relief for a convex turtle shell/head.

    All three axes share the same unit (pixels), which guarantees the
    orthographic render below is a true 1:1-scale representation.

    UV coordinates are the normalised (x/W, y/H) pixel positions ∈ [0, 1],
    mapping each 3-D surface point to its original texture sample.

    Returns
    -------
    dict with keys:
      pts3d     (N, 3) float32   3-D point positions [X, Y, Z]
      colors    (N, 3) uint8     RGB texture colours
      uv_coords (N, 2) float32   UV texture coords  (u=col/W, v=row/H)
      pts2d     (N, 2) int32     source pixel (col, row) indices
    """
    h, w  = depth_map.shape
    ys, xs = np.where(mask > 0)

    if len(xs) == 0:
        return dict(
            pts3d     = np.empty((0, 3), np.float32),
            colors    = np.empty((0, 3), np.uint8),
            uv_coords = np.empty((0, 2), np.float32),
            pts2d     = np.empty((0, 2), np.int32),
        )

    # ── 2-D pixel offsets from centre ───────────────────────────────────────
    cx, cy = w / 2.0, h / 2.0
    x3d = xs.astype(np.float32) - cx
    y3d = ys.astype(np.float32) - cy

    # ── Normalised depth → Z in pixel units ─────────────────────────────────
    z_raw = depth_map[ys, xs].astype(np.float32)
    z_min, z_max = z_raw.min(), z_raw.max()
    z_norm = (z_raw - z_min) / (z_max - z_min + 1e-6)   # [0, 1]  — 1 = closest
    z3d = z_norm * float(max(h, w)) * Z_DEPTH_FRACTION   # pixel units

    pts3d     = np.stack([x3d, y3d, z3d], axis=1)
    colors    = image_rgb[ys, xs]                         # (N, 3)
    uv_coords = np.stack(
        [xs.astype(np.float32) / max(w - 1, 1),
         ys.astype(np.float32) / max(h - 1, 1)], axis=1
    )
    pts2d = np.stack([xs, ys], axis=1).astype(np.int32)

    return dict(pts3d=pts3d, colors=colors, uv_coords=uv_coords, pts2d=pts2d)


# ─────────────────────────────────────────────────────────────────────────────
# 4b · 3D Mesh Exporter (NEW)
# ─────────────────────────────────────────────────────────────────────────────

def export_ply_binary(mesh: Dict[str, np.ndarray], filepath: str) -> None:
    """
    Exports the point cloud mesh to a binary PLY file format.
    PLY is a standard 3D format that natively supports RGB vertex colors
    and can be natively opened in viewers like MeshLab, Blender, or Windows 3D Viewer.
    """
    pts = mesh["pts3d"]
    colors = mesh["colors"]

    if len(pts) == 0:
        return

    # Prepare header
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(pts)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    )

    # Construct structured NumPy array for fast binary writing
    vertex_data = np.empty(len(pts), dtype=[
        ('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
        ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')
    ])
    vertex_data['x'] = pts[:, 0]
    vertex_data['y'] = pts[:, 1]
    vertex_data['z'] = pts[:, 2]
    vertex_data['red'] = colors[:, 0]
    vertex_data['green'] = colors[:, 1]
    vertex_data['blue'] = colors[:, 2]

    with open(filepath, 'wb') as f:
        f.write(header.encode('ascii'))
        f.write(vertex_data.tobytes())


# ─────────────────────────────────────────────────────────────────────────────
# 5 · Z-buffer orthographic renderer
# ─────────────────────────────────────────────────────────────────────────────

def _rot_y(deg: float) -> np.ndarray:
    """3×3 rotation matrix around the Y axis."""
    t = np.radians(deg); c, s = float(np.cos(t)), float(np.sin(t))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)


def _rot_x(deg: float) -> np.ndarray:
    """3×3 rotation matrix around the X axis."""
    t = np.radians(deg); c, s = float(np.cos(t)), float(np.sin(t))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float32)


def render_uv_mesh(
    mesh        : Dict[str, np.ndarray],
    image_shape : Tuple[int, int],
    yaw_deg     : float = RENDER_YAW_DEG,
    pitch_deg   : float = RENDER_PITCH_DEG,
    bg_color    : Tuple[int, int, int] = BG_COLOR,
    point_radius: int   = POINT_RADIUS,
) -> np.ndarray:
    """
    Rasterise the UV mesh to a 2-D image with z-buffer depth ordering.

    The camera is placed at a slight yaw + pitch offset from the frontal view,
    revealing surface curvature while keeping the apparent 2-D size identical
    to the original image (orthographic = 1:1 scale, no perspective distortion).

    Algorithm
    ---------
    1. Centre the point cloud at its centroid.
    2. Apply combined Rx(pitch) · Ry(yaw) rotation.
    3. Shift centroid back (so the turtle stays in frame).
    4. Orthographic projection: screen_x = X + W/2,  screen_y = Y + H/2.
    5. Expand each point to a (2r+1)×(2r+1) splat for dense coverage.
    6. Sort all splatted points back-to-front by Z (painter's algorithm)
       so that front-most geometry overwrites farther-away geometry.
    7. Apply a 3×3 median blur to smooth gaps between adjacent splats.

    Returns
    -------
    rendered : (H, W, 3) uint8 RGB image
    """
    h, w   = image_shape
    pts    = mesh["pts3d"].copy()    # (N, 3)  float32
    colors = mesh["colors"]          # (N, 3)  uint8

    if len(pts) == 0:
        return np.full((h, w, 3), bg_color, dtype=np.uint8)

    # ── Centre, rotate, restore ──────────────────────────────────────────────
    centroid = pts.mean(axis=0)
    pts -= centroid
    R     = _rot_x(pitch_deg) @ _rot_y(yaw_deg)
    pts_r = (R @ pts.T).T
    pts_r += centroid

    # ── Orthographic projection ──────────────────────────────────────────────
    # X and Y are in pixel units centred at (cx, cy), so just shift back.
    x_proj = pts_r[:, 0] + w / 2.0
    y_proj = pts_r[:, 1] + h / 2.0
    z_vals = pts_r[:, 2]                 # used for depth ordering only

    xi = np.round(x_proj).astype(np.int32)
    yi = np.round(y_proj).astype(np.int32)

    # ── Expand to splats (point_radius) ─────────────────────────────────────
    offsets = [
        (dr, dc)
        for dr in range(-point_radius, point_radius + 1)
        for dc in range(-point_radius, point_radius + 1)
    ]
    exp_xi, exp_yi, exp_z, exp_c = [], [], [], []
    for dr, dc in offsets:
        xo = xi + dc
        yo = yi + dr
        valid = (xo >= 0) & (xo < w) & (yo >= 0) & (yo < h)
        exp_xi.append(xo[valid])
        exp_yi.append(yo[valid])
        exp_z.append(z_vals[valid])
        exp_c.append(colors[valid])

    exp_xi = np.concatenate(exp_xi)
    exp_yi = np.concatenate(exp_yi)
    exp_z  = np.concatenate(exp_z)
    exp_c  = np.concatenate(exp_c, axis=0)

    # ── Back-to-front sort (painter's algorithm) ─────────────────────────────
    # Highest Z (= rotated farther) is painted first; nearest overwrites.
    order   = np.argsort(-exp_z)
    lin_idx = exp_yi[order] * w + exp_xi[order]

    canvas = np.full((h, w, 3), bg_color, dtype=np.uint8)
    canvas.reshape(-1, 3)[lin_idx] = exp_c[order]

    # ── Gap-fill: median blur on turtle region ───────────────────────────────
    canvas_bgr = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
    canvas_bgr = cv2.medianBlur(canvas_bgr, 3)
    canvas     = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB)

    return canvas


# ─────────────────────────────────────────────────────────────────────────────
# 6 · Evaluation metrics
# ─────────────────────────────────────────────────────────────────────────────

def _psnr(a: np.ndarray, b: np.ndarray, max_val: float = 255.0) -> float:
    """Peak Signal-to-Noise Ratio in dB (higher = better)."""
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 100.0 if mse < 1e-10 else float(10.0 * np.log10(max_val ** 2 / mse))


def _global_ssim(a: np.ndarray, b: np.ndarray) -> float:
    """
    Global (non-windowed) SSIM — a fast perceptual similarity proxy.

    Uses the standard SSIM formula on the flattened pixel vectors, which
    avoids the sliding-window overhead while preserving the mean/variance/
    covariance structure of the SSIM metric.  Range: typically (0, 1].
    """
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    mu_a, mu_b = a.mean(), b.mean()
    s_a = float(a.std()) + 1e-8
    s_b = float(b.std()) + 1e-8
    s_ab = float(np.mean((a - mu_a) * (b - mu_b)))
    C1 = (0.01 * 255.0) ** 2
    C2 = (0.03 * 255.0) ** 2
    return float(
        ((2.0 * mu_a * mu_b + C1) * (2.0 * s_ab + C2))
        / ((mu_a ** 2 + mu_b ** 2 + C1) * (s_a ** 2 + s_b ** 2 + C2))
    )


def compute_metrics(
    original_rgb : np.ndarray,
    rendered_rgb : np.ndarray,
    mask         : np.ndarray,
) -> Dict[str, float]:
    """
    Compute five complementary fidelity metrics for a (original, render) pair.

    All metrics are evaluated *within the foreground turtle mask only*,
    so background noise and padding artefacts do not affect scores.

    Metrics
    -------
    ssim         Global SSIM on foreground pixels            (↑ better, ≤1)
    psnr_db      PSNR in dB on foreground pixels             (↑ better)
    fg_coverage  Fraction of mask px painted in render       (↑ better, ≤1)
    edge_ssim    SSIM on Canny edge maps (structural detail) (↑ better, ≤1)
    colour_mae   Mean abs. error in CIE-LAB colour space     (↓ better)

    Parameters
    ----------
    original_rgb : (H, W, 3) uint8   source image
    rendered_rgb : (H, W, 3) uint8   z-buffer render
    mask         : (H, W)    uint8   foreground mask (255 = turtle)

    Returns
    -------
    dict mapping metric name → float
    """
    fg = mask > 0

    orig_fg = original_rgb[fg].astype(np.float64)  # (M, 3)
    rend_fg = rendered_rgb[fg].astype(np.float64)

    # ── SSIM ────────────────────────────────────────────────────────────────
    ssim = _global_ssim(orig_fg, rend_fg)

    # ── PSNR ────────────────────────────────────────────────────────────────
    psnr = _psnr(orig_fg, rend_fg)

    # ── Foreground coverage ──────────────────────────────────────────────────
    bg_arr    = np.array(BG_COLOR, dtype=np.uint8)
    is_painted = ~np.all(rendered_rgb[fg] == bg_arr, axis=1)
    fg_coverage = float(is_painted.mean())

    # ── Edge SSIM ────────────────────────────────────────────────────────────
    orig_gray  = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2GRAY)
    rend_gray  = cv2.cvtColor(rendered_rgb, cv2.COLOR_RGB2GRAY)
    orig_edges = cv2.Canny(orig_gray, 40, 120).astype(np.float64)
    rend_edges = cv2.Canny(rend_gray, 40, 120).astype(np.float64)
    edge_ssim  = _global_ssim(orig_edges[fg], rend_edges[fg])

    # ── Colour MAE (CIE-LAB) ─────────────────────────────────────────────────
    orig_lab   = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2LAB).astype(np.float64)
    rend_lab   = cv2.cvtColor(rendered_rgb, cv2.COLOR_RGB2LAB).astype(np.float64)
    colour_mae = float(np.mean(np.abs(orig_lab[fg] - rend_lab[fg])))

    return dict(
        ssim        = round(ssim,        4),
        psnr_db     = round(psnr,        2),
        fg_coverage = round(fg_coverage, 4),
        edge_ssim   = round(edge_ssim,   4),
        colour_mae  = round(colour_mae,  4),
    )


# ─────────────────────────────────────────────────────────────────────────────
# 7 · Side-by-side comparison figure (first 6 images)
# ─────────────────────────────────────────────────────────────────────────────

def _thumb(arr: np.ndarray, max_side: int = 480) -> np.ndarray:
    """Resize an image so its longest side ≤ max_side (for display only)."""
    h, w = arr.shape[:2]
    scale = min(max_side / max(h, w), 1.0)
    if scale < 1.0:
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        arr = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_AREA)
    return arr


def make_comparison_figure(
    records   : List[Dict[str, Any]],
    save_path : str,
    n_show    : int = 6,
) -> str:
    """
    Produce a publication-quality 2-column grid figure.

    Left column  : original 2-D SeaTurtleID2022 photographs
    Right column : corresponding 3-D UV-mapped renders

    Metric annotations are placed beneath each render row.
    A summary statistics table is appended at the bottom.

    Parameters
    ----------
    records   : list of dicts, each with keys
                  image_id, original_rgb, rendered_rgb, mask, metrics
    save_path : output PNG path
    n_show    : how many image rows to display (default 6)

    Returns
    -------
    save_path (for convenience)
    """
    n = min(n_show, len(records))
    if n == 0:
        raise ValueError("No records to visualise.")

    PAD       = 0.03
    DARK_BG   = "#0d0f14"
    MID_GREY  = "#1e2230"
    LIGHT_TXT = "#e8eaf0"
    DIM_TXT   = "#8890a8"
    ACCENT    = "#4fc3f7"
    GREEN     = "#69f0ae"
    AMBER     = "#ffca28"

    # ── Figure layout ────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(13, 3.8 * n + 1.4), facecolor=DARK_BG)
    gs  = GridSpec(
        n + 1, 2,
        figure   = fig,
        hspace   = 0.06,
        wspace   = 0.04,
        top      = 0.94,
        bottom   = 0.02,
        left     = 0.01,
        right    = 0.99,
        height_ratios=[1.0] * n + [0.22],
    )

    # ── Column headers ───────────────────────────────────────────────────────
    for col_i, label in enumerate(["2D Image  (original photograph)",
                                    "3D UV-Mapped Render"]):
        ax_h = fig.add_subplot(gs[0, col_i])
        ax_h.set_facecolor(DARK_BG)
        ax_h.set_xticks([]); ax_h.set_yticks([])
        for sp in ax_h.spines.values():
            sp.set_visible(False)

    fig.text(0.25, 0.97, "2D Image  (original photograph)",
             ha="center", va="top", fontsize=12, color=ACCENT, fontweight="bold")
    fig.text(0.75, 0.97, "3D UV-Mapped Render",
             ha="center", va="top", fontsize=12, color=ACCENT, fontweight="bold")

    # ── Title ────────────────────────────────────────────────────────────────
    fig.text(0.5, 0.995,
             "SeaTurtleID2022 · UV Mapping Quality Comparison",
             ha="center", va="top", fontsize=15,
             color=LIGHT_TXT, fontweight="bold")

    # ── Image rows ───────────────────────────────────────────────────────────
    metric_labels = {
        "ssim":        ("SSIM",      "↑",  "{:.3f}"),
        "psnr_db":     ("PSNR",      "↑",  "{:.1f} dB"),
        "fg_coverage": ("FgCov",     "↑",  "{:.1%}"),
        "edge_ssim":   ("EdgeSSIM",  "↑",  "{:.3f}"),
        "colour_mae":  ("ΔColour",   "↓",  "{:.2f}"),
    }

    for row_i, rec in enumerate(records[:n]):
        orig = _thumb(rec["original_rgb"])
        rend = _thumb(rec["rendered_rgb"])
        m    = rec["metrics"]
        iid  = str(rec["image_id"])

        # Left: original
        ax_l = fig.add_subplot(gs[row_i, 0])
        ax_l.imshow(orig)
        ax_l.set_xticks([]); ax_l.set_yticks([])
        ax_l.set_facecolor(DARK_BG)
        for sp in ax_l.spines.values():
            sp.set_edgecolor(MID_GREY); sp.set_linewidth(0.6)
        ax_l.text(0.01, 0.98, iid, transform=ax_l.transAxes,
                  fontsize=6.5, color=DIM_TXT, va="top", ha="left",
                  bbox=dict(fc=DARK_BG, ec="none", alpha=0.7, pad=1))

        # Right: render + metric annotation
        ax_r = fig.add_subplot(gs[row_i, 1])
        ax_r.imshow(rend)
        ax_r.set_xticks([]); ax_r.set_yticks([])
        ax_r.set_facecolor(DARK_BG)
        for sp in ax_r.spines.values():
            sp.set_edgecolor(MID_GREY); sp.set_linewidth(0.6)

        # Metric badge in the bottom-right corner of the render cell
        metric_parts = []
        for key, (lbl, arrow, fmt) in metric_labels.items():
            val = m.get(key, float("nan"))
            metric_parts.append(f"{lbl}: {fmt.format(val)}")
        badge = "   ·   ".join(metric_parts)
        ax_r.text(0.99, 0.01, badge,
                  transform=ax_r.transAxes,
                  fontsize=6.2, color=GREEN, va="bottom", ha="right",
                  bbox=dict(fc="#00000088", ec="none", pad=2))

    # ── Aggregate metric summary table ───────────────────────────────────────
    ax_t = fig.add_subplot(gs[n, :])
    ax_t.set_facecolor(MID_GREY)
    ax_t.set_xticks([]); ax_t.set_yticks([])
    for sp in ax_t.spines.values():
        sp.set_edgecolor("#2d3250"); sp.set_linewidth(0.8)

    all_metrics = [r["metrics"] for r in records[:n]]
    col_order   = ["ssim", "psnr_db", "fg_coverage", "edge_ssim", "colour_mae"]
    col_names   = ["SSIM ↑", "PSNR ↑ (dB)", "FgCoverage ↑", "EdgeSSIM ↑", "ΔColour ↓"]

    stats_rows  = []
    for agg_fn, agg_lbl in [
        (np.mean,   "Mean"),
        (np.std,    "Std"),
        (np.min,    "Min"),
        (np.max,    "Max"),
    ]:
        row = [agg_lbl] + [
            f"{agg_fn([m[k] for m in all_metrics]):.4g}"
            for k in col_order
        ]
        stats_rows.append(row)

    tbl = ax_t.table(
        cellText    = stats_rows,
        colLabels   = [""] + col_names,
        cellLoc     = "center",
        loc         = "center",
        bbox        = [0.0, 0.0, 1.0, 1.0],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)

    for (ri, ci), cell in tbl.get_celld().items():
        cell.set_facecolor(MID_GREY if ri > 0 else "#252940")
        cell.set_edgecolor("#2d3250")
        cell.set_linewidth(0.5)
        txt_color = AMBER if ri == 0 else LIGHT_TXT
        if ci == 0 and ri > 0:
            txt_color = DIM_TXT
        cell.get_text().set_color(txt_color)
        cell.get_text().set_fontweight("bold" if ri == 0 else "normal")

    fig.savefig(save_path, dpi=140, bbox_inches="tight",
                facecolor=DARK_BG, edgecolor="none")
    plt.close(fig)
    print(f"[UV] Comparison figure saved → {save_path}")
    return save_path


# ─────────────────────────────────────────────────────────────────────────────
# 8 · Main pipeline function
# ─────────────────────────────────────────────────────────────────────────────

def run_uv_mapping_pipeline(
    root_dir       : str,
    metadata_df    : pd.DataFrame,
    output_dir     : str = "uv_outputs",
    n_images       : Optional[int] = None,
    split          : str = "train",
    save_renders   : bool = True,
    save_3d_meshes : bool = True,
) -> Tuple[pd.DataFrame, str]:
    """
    End-to-end UV mapping pipeline for SeaTurtleID2022 images.

    Parameters
    ----------
    root_dir       : AnimalCLEF 2026 dataset root (must contain ``images/`` dir)
    metadata_df    : full pipeline metadata DataFrame (as loaded by the main
                     pipeline from wildlife_datasets or a CSV)
    output_dir     : directory where renders, CSV, and comparison figure are saved
    n_images       : number of images to process; None = all SeaTurtleID2022 images
    split          : which dataset split to process ('train' or 'test')
    save_renders   : if True, saves each rendered PNG to output_dir/renders/
    save_3d_meshes : if True, saves each interactive 3D mesh (.ply) to output_dir/meshes/

    Returns
    -------
    metrics_df   : pd.DataFrame with columns
                   [image_id, path, ssim, psnr_db, fg_coverage,
                    edge_ssim, colour_mae]
    figure_path  : absolute path to the 6-image comparison PNG
    """
    os.makedirs(output_dir, exist_ok=True)
    renders_dir = os.path.join(output_dir, "renders")
    meshes_dir  = os.path.join(output_dir, "meshes")
    
    if save_renders:
        os.makedirs(renders_dir, exist_ok=True)
    if save_3d_meshes:
        os.makedirs(meshes_dir, exist_ok=True)

    # ── Filter to SeaTurtleID2022 ────────────────────────────────────────────
    subset = (
        metadata_df[
            (metadata_df["dataset"] == SPECIES_NAME)
            & (metadata_df["split"]   == split)
        ]
        .copy()
        .reset_index(drop=True)
    )
    if n_images is not None:
        subset = subset.head(n_images)

    if subset.empty:
        raise ValueError(
            f"No '{SPECIES_NAME}' images found for split='{split}'. "
            f"Check your root_dir and metadata_df."
        )

    print(
        f"[UV] Pipeline start — {len(subset)} {SPECIES_NAME} images "
        f"(split='{split}', device={DEVICE})"
    )

    records : List[Dict[str, Any]] = []
    rows    : List[Dict[str, Any]] = []

    for _, row in tqdm(subset.iterrows(), total=len(subset),
                       desc="[UV] Processing", unit="img"):

        img_rel  = row["path"]
        img_path = os.path.join(root_dir, img_rel)
        img_id   = row.get("image_id", row.name)

        # ── Load image ───────────────────────────────────────────────────────
        try:
            pil_img   = Image.open(img_path).convert("RGB")
            image_rgb = np.array(pil_img, dtype=np.uint8)
            image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        except Exception as exc:
            print(f"[UV] WARNING: skipping {img_path}  ({exc})")
            continue

        # ── Step 1: depth estimation ─────────────────────────────────────────
        depth = estimate_depth(pil_img)

        # ── Step 2: background removal (depth-guided) ────────────────────────
        mask, _bgra = remove_background(image_bgr, depth_map=depth)

        # ── Step 3: UV mesh construction ─────────────────────────────────────
        mesh = build_uv_mesh(image_rgb, depth, mask)

        # ── Step 3.5: Save 3-D mesh (.ply) ───────────────────────────────────
        if save_3d_meshes:
            stem     = Path(img_path).stem
            ply_path = os.path.join(meshes_dir, f"{stem}.ply")
            export_ply_binary(mesh, ply_path)

        # ── Step 4: 3-D render ───────────────────────────────────────────────
        h, w     = image_rgb.shape[:2]
        rendered = render_uv_mesh(mesh, (h, w))

        # ── Step 5: quality metrics ──────────────────────────────────────────
        m = compute_metrics(image_rgb, rendered, mask)
        m["image_id"] = img_id
        m["path"]     = img_rel
        rows.append(m)

        # ── Save render (optional) ───────────────────────────────────────────
        render_path = None
        if save_renders:
            stem        = Path(img_path).stem
            render_path = os.path.join(renders_dir, f"{stem}_3d.png")
            Image.fromarray(rendered).save(render_path)

        records.append(dict(
            image_id    = img_id,
            original_rgb= image_rgb,
            rendered_rgb= rendered,
            mask        = mask,
            metrics     = m,
            render_path = render_path,
        ))

    # ── Metrics table ────────────────────────────────────────────────────────
    metrics_df = pd.DataFrame(rows)
    ordered_cols = ["image_id", "path", "ssim", "psnr_db",
                    "fg_coverage", "edge_ssim", "colour_mae"]
    ordered_cols = [c for c in ordered_cols if c in metrics_df.columns]
    extra_cols   = [c for c in metrics_df.columns if c not in ordered_cols]
    metrics_df   = metrics_df[ordered_cols + extra_cols]

    csv_path = os.path.join(output_dir, "uv_metrics.csv")
    metrics_df.to_csv(csv_path, index=False)
    print(f"[UV] Metrics CSV  → {csv_path}  ({len(metrics_df)} rows)")

    # ── Comparison figure ────────────────────────────────────────────────────
    fig_path = os.path.join(output_dir, "comparison_6.png")
    make_comparison_figure(records, fig_path, n_show=6)

    # ── Console summary ──────────────────────────────────────────────────────
    print("\n── UV Mapping Metric Summary " + "─" * 40)
    display_cols = [c for c in ["ssim", "psnr_db", "fg_coverage",
                                 "edge_ssim", "colour_mae"]
                    if c in metrics_df.columns]
    print(metrics_df[display_cols].describe().round(4).to_string())
    print("─" * 68 + "\n")

    release_depth_model()
    return metrics_df, os.path.abspath(fig_path)


# ─────────────────────────────────────────────────────────────────────────────
# 9 · CLI entry-point
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "SeaTurtleID2022 UV Mapping feature module for AnimalCLEF 2026.\n"
            "Generates 3-D UV-mapped renders, computes fidelity metrics, and\n"
            "produces a side-by-side comparison figure for the first 6 images."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--root-dir", required=True,
        help="AnimalCLEF 2026 dataset root directory (contains images/ folder).",
    )
    p.add_argument(
        "--output-dir", default="uv_outputs",
        help="Output directory for renders, CSV, and comparison figure (default: uv_outputs).",
    )
    p.add_argument(
        "--n-images", type=int, default=None,
        help="Number of images to process (default: all SeaTurtleID2022 images).",
    )
    p.add_argument(
        "--split", default="train", choices=["train", "test"],
        help="Dataset split to process (default: train).",
    )
    p.add_argument(
        "--no-save-renders", action="store_true",
        help="Skip saving individual render PNGs.",
    )
    p.add_argument(
        "--no-save-meshes", action="store_true",
        help="Skip saving raw interactive 3D point cloud (.ply) files.",
    )
    p.add_argument(
        "--yaw",   type=float, default=RENDER_YAW_DEG,
        help=f"Camera yaw angle in degrees (default: {RENDER_YAW_DEG}).",
    )
    p.add_argument(
        "--pitch", type=float, default=RENDER_PITCH_DEG,
        help=f"Camera pitch angle in degrees (default: {RENDER_PITCH_DEG}).",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    # Allow overriding render angles from CLI
    RENDER_YAW_DEG   = args.yaw
    RENDER_PITCH_DEG = args.pitch

    # ── Load metadata (wildlife-datasets or CSV fallback) ────────────────────
    meta_csv = os.path.join(args.root_dir, "metadata.csv")
    if os.path.isfile(meta_csv):
        meta = pd.read_csv(meta_csv)
    else:
        try:
            from wildlife_datasets.datasets import AnimalCLEF2026
            ds   = AnimalCLEF2026(root=args.root_dir, transform=None, load_label=True)
            meta = ds.metadata.copy()
        except Exception as e:
            raise FileNotFoundError(
                f"Could not find metadata.csv in {args.root_dir} and "
                f"wildlife_datasets failed: {e}"
            )

    metrics_df, fig_path = run_uv_mapping_pipeline(
        root_dir       = args.root_dir,
        metadata_df    = meta,
        output_dir     = args.output_dir,
        n_images       = args.n_images,
        split          = args.split,
        save_renders   = not args.no_save_renders,
        save_3d_meshes = not args.no_save_meshes,
    )

    print(f"\n✓  Comparison figure : {fig_path}")
    print(f"✓  Metrics CSV       : {os.path.join(args.output_dir, 'uv_metrics.csv')}")