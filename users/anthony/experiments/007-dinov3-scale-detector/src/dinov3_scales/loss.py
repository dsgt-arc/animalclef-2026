"""DM-Count-style optimal transport loss for point-supervised counting."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _total_variation(density: torch.Tensor) -> torch.Tensor:
    """Total variation regularization on density map.

    Args:
        density: (B, 1, H, W) predicted density map (after sigmoid).

    Returns:
        Scalar TV loss.
    """
    grad_x = torch.abs(density[:, :, :, 1:] - density[:, :, :, :-1])
    grad_y = torch.abs(density[:, :, 1:, :] - density[:, :, :-1, :])
    return grad_x.sum() + grad_y.sum()


def ot_counting_loss(
    pred_density: torch.Tensor,
    gt_points: list[torch.Tensor],
    gt_counts: torch.Tensor,
    lambda_ot: float = 0.1,
    lambda_tv: float = 0.01,
    ot_blur: float = 5.0,
    ot_size: int = 64,
) -> tuple[torch.Tensor, dict[str, float]]:
    """DM-Count-style OT loss for point-supervised density estimation.

    Args:
        pred_density: (B, 1, H, W) raw logits — sigmoid applied internally.
        gt_points: List of B tensors, each (N_i, 2) with (x, y) coords in pixel space.
        gt_counts: (B,) ground truth point counts per sample.
        lambda_ot: Weight for OT (Sinkhorn) loss.
        lambda_tv: Weight for total variation regularization.
        ot_blur: Blur parameter for Sinkhorn divergence.
        ot_size: Downsample density to this size for OT computation.

    Returns:
        (total_loss, loss_dict) where loss_dict has individual components.
    """
    from geomloss import SamplesLoss

    B, _, H, W = pred_density.shape
    density = torch.sigmoid(pred_density)

    # 1. Count loss: L1 between predicted sum and GT count
    pred_counts = density.view(B, -1).sum(dim=1)
    loss_count = F.l1_loss(pred_counts, gt_counts.to(pred_density.device))

    # 2. OT loss: Sinkhorn divergence between predicted density and GT points
    sinkhorn = SamplesLoss("sinkhorn", blur=ot_blur, scaling=0.9)
    loss_ot = torch.tensor(0.0, device=pred_density.device)
    n_valid = 0

    for b in range(B):
        pts = gt_points[b]
        if len(pts) == 0:
            continue

        # Downsample density for computational efficiency
        density_b = density[b : b + 1]  # (1, 1, H, W)
        density_small = F.interpolate(
            density_b, size=(ot_size, ot_size), mode="bilinear", align_corners=False
        )
        density_flat = density_small.view(-1)  # (ot_size^2,)

        # Avoid degenerate case where density sums to ~0
        density_sum = density_flat.sum()
        if density_sum < 1e-6:
            continue

        # Spatial softmax: normalize density to probability distribution
        weights = density_flat / density_sum  # (ot_size^2,)

        # Generate pixel coordinates for downsampled grid
        gy, gx = torch.meshgrid(
            torch.linspace(0, H - 1, ot_size, device=pred_density.device),
            torch.linspace(0, W - 1, ot_size, device=pred_density.device),
            indexing="ij",
        )
        grid_coords = torch.stack(
            [gx.reshape(-1), gy.reshape(-1)], dim=1
        )  # (ot_size^2, 2)

        # Weighted point cloud from predicted density
        # SamplesLoss expects (1, N, D) with weights (1, N)
        pred_cloud = grid_coords.unsqueeze(0)  # (1, ot_size^2, 2)
        pred_weights = weights.unsqueeze(0)  # (1, ot_size^2)

        # GT point cloud with uniform weights
        gt_cloud = pts.to(pred_density.device).float().unsqueeze(0)  # (1, N_i, 2)
        gt_weights = torch.ones(1, len(pts), device=pred_density.device) / len(pts)

        loss_ot += sinkhorn(pred_weights, pred_cloud, gt_weights, gt_cloud)
        n_valid += 1

    if n_valid > 0:
        loss_ot = loss_ot / n_valid

    # 3. TV regularization (normalized by batch size and spatial dimensions)
    loss_tv = _total_variation(density) / (B * H * W)

    total = loss_count + lambda_ot * loss_ot + lambda_tv * loss_tv

    return total, {
        "count": loss_count.item(),
        "ot": loss_ot.item(),
        "tv": loss_tv.item(),
        "total": total.item(),
    }
