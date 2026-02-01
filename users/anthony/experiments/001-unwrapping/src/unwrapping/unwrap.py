"""Texture unwrapping via Delaunay triangulation, barycentric interpolation, and griddata remap."""

import numpy as np
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter
from scipy.spatial import Delaunay


def create_pixel_grid(height: int, width: int, normalize: bool = True) -> np.ndarray:
    """Create a grid of pixel coordinates.

    Args:
        height: Image height
        width: Image width
        normalize: If True, normalize coordinates to [0, 1]

    Returns:
        Coordinate grid of shape (H, W, 2) with (x, y) at each position
    """
    y_coords = np.arange(height)
    x_coords = np.arange(width)

    # Create meshgrid (x, y)
    xx, yy = np.meshgrid(x_coords, y_coords)

    # Stack to (H, W, 2)
    coords = np.stack([xx, yy], axis=-1).astype(np.float32)

    if normalize:
        coords[..., 0] /= width - 1 if width > 1 else 1
        coords[..., 1] /= height - 1 if height > 1 else 1

    return coords


def compute_barycentric_coords(
    points: np.ndarray,
    triangles: np.ndarray,
    query_points: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute barycentric coordinates for query points within triangles.

    Args:
        points: Triangle vertex positions, shape (N, 2)
        triangles: Triangle vertex indices, shape (M, 3)
        query_points: Points to find barycentric coords for, shape (Q, 2)

    Returns:
        barycentric_coords: Shape (Q, 3) barycentric coordinates
        triangle_indices: Shape (Q,) index of containing triangle (-1 if outside)
    """
    # Build Delaunay triangulation for point location
    tri = Delaunay(points)

    # Find which triangle each query point is in
    triangle_indices = tri.find_simplex(query_points)

    # Compute barycentric coordinates
    n_queries = len(query_points)
    barycentric_coords = np.zeros((n_queries, 3), dtype=np.float32)

    valid_mask = triangle_indices >= 0

    if valid_mask.any():
        # Get the triangles containing valid points
        valid_tri_idx = triangle_indices[valid_mask]
        valid_queries = query_points[valid_mask]

        # Get transform matrices from Delaunay
        # transform[i] maps points to barycentric coordinates for simplex i
        transforms = tri.transform[valid_tri_idx]

        # Compute barycentric coordinates
        # First two coords from transform, third is 1 - sum
        delta = valid_queries - transforms[:, 2]
        bary = np.einsum("ijk,ik->ij", transforms[:, :2], delta)
        bary_full = np.column_stack([bary, 1 - bary.sum(axis=1)])

        barycentric_coords[valid_mask] = bary_full

    return barycentric_coords, triangle_indices


def interpolate_colors(
    colors: np.ndarray,
    uv_coords: np.ndarray,
    mask: np.ndarray,
    output_size: tuple[int, int] = (256, 256),
) -> np.ndarray:
    """Interpolate colors from UV coordinates to create unwrapped texture.

    Args:
        colors: Original image colors, shape (H, W, 3)
        uv_coords: UV coordinates for each pixel, shape (H, W, 2)
        mask: Binary mask of valid pixels, shape (H, W)
        output_size: Size of output texture (H, W)

    Returns:
        Unwrapped texture image of shape (output_H, output_W, 3)
    """
    out_h, out_w = output_size

    # Get masked pixels
    mask_y, mask_x = np.where(mask)
    n_points = len(mask_y)

    if n_points < 3:
        # Not enough points for triangulation
        return np.zeros((out_h, out_w, 3), dtype=np.uint8)

    # Get UV coordinates and colors for masked pixels
    uv_masked = uv_coords[mask_y, mask_x]  # (N, 2)
    colors_masked = colors[mask_y, mask_x]  # (N, 3)

    # Normalize UV to [0, 1] range
    uv_min = uv_masked.min(axis=0)
    uv_max = uv_masked.max(axis=0)
    uv_range = uv_max - uv_min
    uv_range = np.where(uv_range > 0, uv_range, 1.0)
    uv_normalized = (uv_masked - uv_min) / uv_range

    # Build Delaunay triangulation on UV coordinates
    try:
        tri = Delaunay(uv_normalized)
    except Exception:
        # Degenerate case - return empty texture
        return np.zeros((out_h, out_w, 3), dtype=np.uint8)

    # Create output grid
    output_grid = create_pixel_grid(out_h, out_w, normalize=True)
    output_grid_flat = output_grid.reshape(-1, 2)

    # Find which triangle each output pixel falls into
    simplex_indices = tri.find_simplex(output_grid_flat)

    # Initialize output
    output_colors = np.zeros((out_h * out_w, 3), dtype=np.float32)
    valid_mask = simplex_indices >= 0

    if valid_mask.any():
        # Get barycentric coordinates for valid pixels
        valid_queries = output_grid_flat[valid_mask]
        valid_simplices = simplex_indices[valid_mask]

        # Compute barycentric coordinates
        transforms = tri.transform[valid_simplices]
        delta = valid_queries - transforms[:, 2]
        bary = np.einsum("ijk,ik->ij", transforms[:, :2], delta)
        bary_weights = np.column_stack([bary, 1 - bary.sum(axis=1)])

        # Clamp weights to [0, 1] for numerical stability
        bary_weights = np.clip(bary_weights, 0, 1)
        bary_weights /= bary_weights.sum(axis=1, keepdims=True) + 1e-8

        # Get vertex colors for each triangle
        vertex_indices = tri.simplices[valid_simplices]  # (K, 3)
        vertex_colors = colors_masked[vertex_indices]  # (K, 3, 3)

        # Interpolate colors using barycentric weights
        interpolated = np.einsum("ki,kic->kc", bary_weights, vertex_colors)
        output_colors[valid_mask] = interpolated

    # Reshape to image
    output_texture = output_colors.reshape(out_h, out_w, 3)

    # Convert to uint8
    output_texture = np.clip(output_texture, 0, 255).astype(np.uint8)

    return output_texture


def unwrap_texture(
    image: np.ndarray,
    uv_coords: np.ndarray,
    mask: np.ndarray | None = None,
    output_size: tuple[int, int] = (256, 256),
) -> np.ndarray:
    """Unwrap image texture using UV mapping.

    Args:
        image: Input image, shape (H, W, 3)
        uv_coords: UV coordinates for each pixel, shape (H, W, 2)
        mask: Optional binary mask of valid pixels. If None, use non-zero pixels.
        output_size: Size of output texture (H, W)

    Returns:
        Unwrapped texture image of shape (output_H, output_W, 3)
    """
    h, w = image.shape[:2]

    if mask is None:
        # Use non-zero pixels as mask
        mask = image.sum(axis=-1) > 0

    # Ensure mask is boolean
    mask = mask.astype(bool)

    # Unwrap using barycentric interpolation
    texture = interpolate_colors(image, uv_coords, mask, output_size)

    return texture


def smooth_uv_field(
    uv_coords: np.ndarray,
    mask: np.ndarray,
    sigma: float = 2.0,
) -> np.ndarray:
    """Apply Gaussian smoothing to a UV field within a foreground mask.

    Args:
        uv_coords: UV coordinates, shape (H, W, 2)
        mask: Binary mask of valid pixels, shape (H, W)
        sigma: Gaussian kernel sigma

    Returns:
        Smoothed UV coordinates, shape (H, W, 2)
    """
    mask_bool = mask.astype(bool)
    smoothed = np.zeros_like(uv_coords)

    for c in range(2):
        channel = np.zeros_like(uv_coords[..., c])
        channel[mask_bool] = uv_coords[..., c][mask_bool]

        # Smooth the values and the mask separately, then divide to handle edges
        smoothed_vals = gaussian_filter(channel, sigma=sigma)
        smoothed_mask = gaussian_filter(mask_bool.astype(np.float64), sigma=sigma)
        smoothed_mask = np.maximum(smoothed_mask, 1e-8)

        result = smoothed_vals / smoothed_mask
        result[~mask_bool] = 0.0
        smoothed[..., c] = result

    return smoothed


def unwrap_texture_remap(
    image: np.ndarray,
    uv_coords: np.ndarray,
    mask: np.ndarray | None = None,
    output_size: tuple[int, int] = (256, 256),
) -> np.ndarray:
    """Unwrap image texture using griddata scattered interpolation.

    More robust than Delaunay for noisy UV fields (e.g. from MLP/SIREN).
    Uses linear interpolation with nearest-neighbor fallback for gaps.

    Args:
        image: Input image, shape (H, W, 3)
        uv_coords: UV coordinates for each pixel, shape (H, W, 2)
        mask: Optional binary mask of valid pixels. If None, use non-zero pixels.
        output_size: Size of output texture (H, W)

    Returns:
        Unwrapped texture image of shape (output_H, output_W, 3)
    """
    h, w = image.shape[:2]
    out_h, out_w = output_size

    if mask is None:
        mask = image.sum(axis=-1) > 0
    mask = mask.astype(bool)

    # Get foreground pixel UV coords and colors
    mask_y, mask_x = np.where(mask)
    n_points = len(mask_y)

    if n_points < 3:
        return np.zeros((out_h, out_w, 3), dtype=np.uint8)

    uv_masked = uv_coords[mask_y, mask_x]  # (N, 2)
    colors_masked = image[mask_y, mask_x].astype(np.float64)  # (N, 3)

    # Normalize UV to [0, 1]
    uv_min = uv_masked.min(axis=0)
    uv_max = uv_masked.max(axis=0)
    uv_range = uv_max - uv_min
    uv_range = np.where(uv_range > 0, uv_range, 1.0)
    uv_normalized = (uv_masked - uv_min) / uv_range

    # Build output grid in [0, 1]
    grid_y, grid_x = np.mgrid[0:out_h, 0:out_w]
    grid_x = grid_x.astype(np.float64) / max(out_w - 1, 1)
    grid_y = grid_y.astype(np.float64) / max(out_h - 1, 1)

    # Interpolate each color channel with griddata
    output_texture = np.zeros((out_h, out_w, 3), dtype=np.float64)
    for c in range(3):
        # Linear interpolation first
        filled = griddata(
            uv_normalized, colors_masked[:, c], (grid_x, grid_y), method="linear"
        )
        # Nearest-neighbor fallback for NaN gaps
        nan_mask = np.isnan(filled)
        if nan_mask.any():
            nearest = griddata(
                uv_normalized,
                colors_masked[:, c],
                (grid_x[nan_mask], grid_y[nan_mask]),
                method="nearest",
            )
            filled[nan_mask] = nearest
        output_texture[..., c] = filled

    return np.clip(output_texture, 0, 255).astype(np.uint8)


def batch_unwrap(
    images: list[np.ndarray],
    uv_coords_list: list[np.ndarray],
    masks: list[np.ndarray] | None = None,
    output_size: tuple[int, int] = (256, 256),
) -> list[np.ndarray]:
    """Unwrap multiple images.

    Args:
        images: List of input images
        uv_coords_list: List of UV coordinate arrays
        masks: Optional list of masks
        output_size: Size of output textures

    Returns:
        List of unwrapped texture images
    """
    results = []
    for i, (img, uv) in enumerate(zip(images, uv_coords_list)):
        mask = masks[i] if masks is not None else None
        texture = unwrap_texture(img, uv, mask, output_size)
        results.append(texture)
    return results
