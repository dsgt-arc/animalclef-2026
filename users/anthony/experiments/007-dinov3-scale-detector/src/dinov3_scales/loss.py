"""Loss functions for point-supervised scale detection."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def focal_count_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    lambda_count: float = 0.1,
    lambda_tv: float = 0.01,
    alpha: float = 2.0,
    beta: float = 4.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Focal loss + count regularization + TV smoothing.

    Combines CenterNet-style focal loss (for sharp peak detection) with
    a global count term (to suppress over-detection) and TV regularization
    (to suppress noisy activations between real peaks).

    Args:
        pred: (B, 1, H, W) raw logits — sigmoid applied internally.
        target: (B, 1, H, W) GT heatmap [0, 1] (Gaussian-rendered).
        lambda_count: Weight for count loss term.
        lambda_tv: Weight for TV regularization.
        alpha: Focal exponent for hard examples.
        beta: Suppression exponent for negatives near peaks.

    Returns:
        (total_loss, loss_dict) with individual components.
    """
    from lizard_scales.train import gaussian_focal_loss

    loss_focal = gaussian_focal_loss(pred, target, alpha=alpha, beta=beta)

    # Count loss: L1 between predicted and GT heatmap sums
    pred_sig = torch.sigmoid(pred).clamp(1e-4, 1 - 1e-4)
    pred_sum = pred_sig.view(pred.shape[0], -1).sum(dim=1)
    target_sum = target.view(target.shape[0], -1).sum(dim=1)
    loss_count = F.l1_loss(pred_sum, target_sum)

    # TV regularization
    B, _, H, W = pred.shape
    loss_tv = total_variation(pred_sig) / (B * H * W)

    total = loss_focal + lambda_count * loss_count + lambda_tv * loss_tv

    return total, {
        "focal": loss_focal.item(),
        "count": loss_count.item(),
        "tv": loss_tv.item(),
        "total": total.item(),
    }


def total_variation(density: torch.Tensor) -> torch.Tensor:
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
    # Batched: downsample all densities at once, pad GT points, single SamplesLoss call
    sinkhorn = SamplesLoss("sinkhorn", blur=ot_blur, scaling=0.9, backend="tensorized")

    # Downsample all densities at once
    density_small = F.interpolate(
        density, size=(ot_size, ot_size), mode="bilinear", align_corners=False
    )  # (B, 1, ot_size, ot_size)
    density_flat = density_small.view(B, -1)  # (B, ot_size^2)

    # Pre-compute grid coords (shared across batch)
    gy, gx = torch.meshgrid(
        torch.linspace(0, H - 1, ot_size, device=pred_density.device),
        torch.linspace(0, W - 1, ot_size, device=pred_density.device),
        indexing="ij",
    )
    grid_coords = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=1)  # (ot_size^2, 2)
    pred_cloud = (
        grid_coords.unsqueeze(0).expand(B, -1, -1).contiguous()
    )  # (B, ot_size^2, 2)

    # Normalize density to weights per sample
    density_sums = density_flat.sum(dim=1, keepdim=True).clamp(min=1e-6)  # (B, 1)
    pred_weights = density_flat / density_sums  # (B, ot_size^2)

    # Pad GT points to max length for batched computation
    valid_mask = torch.zeros(B, dtype=torch.bool, device=pred_density.device)
    max_pts = max(len(p) for p in gt_points) if gt_points else 1
    max_pts = max(max_pts, 1)  # at least 1 to avoid empty tensors
    gt_cloud = torch.zeros(B, max_pts, 2, device=pred_density.device)
    gt_weights_batch = torch.zeros(B, max_pts, device=pred_density.device)

    for b in range(B):
        pts = gt_points[b]
        n = len(pts)
        if n == 0:
            continue
        valid_mask[b] = True
        gt_cloud[b, :n] = pts.to(pred_density.device).float()
        gt_weights_batch[b, :n] = 1.0 / n  # uniform, zero-padded entries stay 0

    if valid_mask.any():
        # Run batched Sinkhorn — geomloss handles per-sample weight normalization
        ot_losses = sinkhorn(
            pred_weights, pred_cloud, gt_weights_batch, gt_cloud
        )  # (B,)
        loss_ot = ot_losses[valid_mask].mean()
    else:
        loss_ot = torch.tensor(0.0, device=pred_density.device)

    # 3. TV regularization (normalized by batch size and spatial dimensions)
    loss_tv = total_variation(density) / (B * H * W)

    total = loss_count + lambda_ot * loss_ot + lambda_tv * loss_tv

    return total, {
        "count": loss_count.item(),
        "ot": loss_ot.item(),
        "tv": loss_tv.item(),
        "total": total.item(),
    }


class UncertaintyWeightedLoss(torch.nn.Module):
    """Kendall et al. uncertainty-weighted multi-task loss.

    Each task gets a learnable log_sigma parameter. The weighted loss is:
        loss_i / (2 * exp(2 * log_sigma_i)) + log_sigma_i

    High log_sigma → low weight (noisy task). The +log_sigma regularizer
    prevents all sigmas from diverging to infinity.
    """

    def __init__(self, task_names: list[str]):
        super().__init__()
        self.task_names = task_names
        self.log_sigmas = torch.nn.Parameter(torch.zeros(len(task_names)))

    def forward(
        self, losses: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Weight losses by learned uncertainties.

        Args:
            losses: Dict mapping task name → scalar loss tensor (must require grad).

        Returns:
            (total_loss, info_dict) where info_dict has per-task log_sigma values.
        """
        total = torch.tensor(0.0, device=self.log_sigmas.device)
        info = {}
        for i, name in enumerate(self.task_names):
            log_sigma = self.log_sigmas[i]
            precision = torch.exp(-2 * log_sigma)
            total = total + 0.5 * precision * losses[name] + log_sigma
            info[f"{name}_log_sigma"] = log_sigma.item()
            info[name] = losses[name].item()
        info["total"] = total.item()
        return total, info
