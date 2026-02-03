"""Image quality metrics for texture weighting."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class QualityMetrics:
    """Container for quality metrics."""

    sharpness: torch.Tensor  # [H, W]
    view_angle: torch.Tensor  # [H, W]
    boundary_distance: torch.Tensor  # [H, W]
    combined: torch.Tensor  # [H, W]


def compute_sharpness(
    texture: torch.Tensor,
    kernel_size: int = 3,
) -> torch.Tensor:
    """Compute sharpness using Laplacian variance.

    Higher variance indicates sharper, more detailed texture.

    Args:
        texture: Texture image [B, H, W, C] or [H, W, C].
        kernel_size: Laplacian kernel size.

    Returns:
        Sharpness map [B, H, W] or [H, W].
    """
    # Handle batched vs unbatched
    squeeze = texture.dim() == 3
    if squeeze:
        texture = texture.unsqueeze(0)

    # Convert to grayscale if color
    if texture.shape[-1] == 3:
        # RGB to grayscale
        gray = (
            0.299 * texture[..., 0] + 0.587 * texture[..., 1] + 0.114 * texture[..., 2]
        )
    else:
        gray = texture[..., 0]

    # Add channel dim for conv2d [B, 1, H, W]
    gray = gray.unsqueeze(1)

    # Laplacian kernel
    laplacian = torch.tensor(
        [[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=texture.dtype, device=texture.device
    ).view(1, 1, 3, 3)

    # Apply Laplacian
    padding = kernel_size // 2
    laplacian_response = F.conv2d(gray, laplacian, padding=padding)

    # Local variance using a sliding window
    window_size = 7
    padding_var = window_size // 2

    # Compute local mean
    ones_kernel = torch.ones(1, 1, window_size, window_size, device=texture.device)
    ones_kernel = ones_kernel / (window_size * window_size)

    local_mean = F.conv2d(laplacian_response, ones_kernel, padding=padding_var)
    local_sq_mean = F.conv2d(laplacian_response**2, ones_kernel, padding=padding_var)

    # Variance = E[X^2] - E[X]^2
    local_var = local_sq_mean - local_mean**2
    local_var = local_var.clamp(min=0)

    # Remove channel dim
    sharpness = local_var.squeeze(1)

    # Normalize to [0, 1]
    sharpness = sharpness - sharpness.min()
    max_val = sharpness.max()
    if max_val > 0:
        sharpness = sharpness / max_val

    if squeeze:
        sharpness = sharpness.squeeze(0)

    return sharpness


def compute_view_angle_weight(
    normals: torch.Tensor,
    view_direction: torch.Tensor,
) -> torch.Tensor:
    """Compute view angle weighting.

    Prefers surfaces facing the camera (frontal views).

    Args:
        normals: Surface normals [B, H, W, 3] or [H, W, 3].
        view_direction: View direction [3] (unit vector pointing from surface to camera).

    Returns:
        View angle weight [B, H, W] or [H, W] in [0, 1].
    """
    squeeze = normals.dim() == 3
    if squeeze:
        normals = normals.unsqueeze(0)

    # Normalize view direction
    view_direction = view_direction / (view_direction.norm() + 1e-8)

    # Dot product: normal · view_dir
    # Positive = facing camera, negative = facing away
    cos_angle = (normals * view_direction).sum(dim=-1)

    # Clamp to [0, 1] - only care about front-facing
    weight = cos_angle.clamp(min=0, max=1)

    if squeeze:
        weight = weight.squeeze(0)

    return weight


def compute_boundary_distance(
    mask: torch.Tensor,
    sigma: float = 10.0,
) -> torch.Tensor:
    """Compute distance from mask boundary.

    Pixels near the mask edge have lower weight to avoid occlusion artifacts.

    Args:
        mask: Binary mask [B, H, W] or [H, W].
        sigma: Falloff parameter (larger = wider transition).

    Returns:
        Boundary distance weight [B, H, W] or [H, W] in [0, 1].
    """
    try:
        import cv2
    except ImportError:
        # Fallback: just return the mask
        return mask.float()

    squeeze = mask.dim() == 2
    if squeeze:
        mask = mask.unsqueeze(0)

    device = mask.device
    batch_size = mask.shape[0]

    weights = []
    for b in range(batch_size):
        mask_np = mask[b].cpu().numpy().astype(np.uint8)

        # Distance transform from boundary
        dist = cv2.distanceTransform(mask_np, cv2.DIST_L2, 5)

        # Soft falloff: weight = 1 - exp(-dist / sigma)
        weight = 1.0 - np.exp(-dist / sigma)

        weights.append(torch.from_numpy(weight).to(device))

    weight = torch.stack(weights, dim=0)

    if squeeze:
        weight = weight.squeeze(0)

    return weight


def compute_quality_weights(
    texture: torch.Tensor,
    visibility: torch.Tensor,
    normals: torch.Tensor | None = None,
    view_direction: torch.Tensor | None = None,
    weights: dict[str, float] | None = None,
) -> QualityMetrics:
    """Compute combined quality weights for texture blending.

    Args:
        texture: UV texture [B, H, W, C].
        visibility: Visibility mask [B, H, W, 1].
        normals: Optional surface normals [B, H, W, 3].
        view_direction: Optional view direction [3].
        weights: Weight factors for each metric. Keys:
            - sharpness: Weight for sharpness (default 1.0)
            - view_angle: Weight for view angle (default 1.0)
            - boundary_distance: Weight for boundary distance (default 0.5)

    Returns:
        QualityMetrics containing individual and combined weights.
    """
    if weights is None:
        weights = {}

    w_sharp = weights.get("sharpness", 1.0)
    w_view = weights.get("view_angle", 1.0)
    w_bound = weights.get("boundary_distance", 0.5)

    # Compute individual metrics
    sharpness = compute_sharpness(texture)

    if normals is not None and view_direction is not None:
        view_angle = compute_view_angle_weight(normals, view_direction)
    else:
        view_angle = torch.ones_like(sharpness)

    # Visibility mask for boundary distance
    vis_mask = visibility.squeeze(-1)
    boundary_distance = compute_boundary_distance(vis_mask > 0.5)

    # Combine weights
    combined = (
        (sharpness**w_sharp) * (view_angle**w_view) * (boundary_distance**w_bound)
    )

    # Zero out non-visible pixels
    combined = combined * vis_mask

    return QualityMetrics(
        sharpness=sharpness,
        view_angle=view_angle,
        boundary_distance=boundary_distance,
        combined=combined,
    )


def save_quality_metrics(
    metrics: QualityMetrics,
    output_path: str | Path,
):
    """Save quality metrics to file.

    Args:
        metrics: QualityMetrics to save.
        output_path: Path to .npz file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez(
        output_path,
        sharpness=metrics.sharpness.cpu().numpy(),
        view_angle=metrics.view_angle.cpu().numpy(),
        boundary_distance=metrics.boundary_distance.cpu().numpy(),
        combined=metrics.combined.cpu().numpy(),
    )


def load_quality_metrics(path: str | Path, device: str = "cpu") -> QualityMetrics:
    """Load quality metrics from file.

    Args:
        path: Path to .npz file.
        device: Device to load tensors to.

    Returns:
        QualityMetrics object.
    """
    data = np.load(path)
    return QualityMetrics(
        sharpness=torch.from_numpy(data["sharpness"]).to(device),
        view_angle=torch.from_numpy(data["view_angle"]).to(device),
        boundary_distance=torch.from_numpy(data["boundary_distance"]).to(device),
        combined=torch.from_numpy(data["combined"]).to(device),
    )
