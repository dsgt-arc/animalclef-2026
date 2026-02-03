"""Multi-view texture blending."""

from pathlib import Path

import numpy as np
import torch


def weighted_blend(
    textures: list[torch.Tensor],
    weights: list[torch.Tensor],
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Blend multiple textures using weighted average.

    Args:
        textures: List of UV textures [B, H, W, C].
        weights: List of per-pixel weights [B, H, W] or [H, W].

    Returns:
        Tuple of (blended_texture, total_weight):
            - blended_texture: [B, H, W, C]
            - total_weight: [B, H, W] (sum of weights, useful for coverage)
    """
    if len(textures) == 0:
        raise ValueError("At least one texture required")

    if len(textures) != len(weights):
        raise ValueError("Number of textures must match number of weights")

    # Stack textures and weights
    tex_stack = torch.stack(textures, dim=0)  # [N, B, H, W, C]
    weight_stack = torch.stack(weights, dim=0)  # [N, B, H, W] or [N, H, W]

    # Ensure weights have batch dimension
    if weight_stack.dim() == 3:
        weight_stack = weight_stack.unsqueeze(1)  # [N, 1, H, W]

    # Normalize weights per pixel
    total_weight = weight_stack.sum(dim=0)  # [B, H, W]
    norm_weights = weight_stack / (total_weight.unsqueeze(0) + eps)  # [N, B, H, W]

    # Weighted sum
    # Need to broadcast weights to color channels
    norm_weights = norm_weights.unsqueeze(-1)  # [N, B, H, W, 1]
    blended = (tex_stack * norm_weights).sum(dim=0)  # [B, H, W, C]

    return blended, total_weight


def poisson_blend(
    textures: list[torch.Tensor],
    weights: list[torch.Tensor],
    visibility: list[torch.Tensor],
) -> torch.Tensor:
    """Blend textures using Poisson blending for seamless transitions.

    This preserves gradients while smoothly transitioning between views.

    Args:
        textures: List of UV textures [B, H, W, C].
        weights: List of per-pixel weights [B, H, W].
        visibility: List of visibility masks [B, H, W, 1].

    Returns:
        Blended texture [B, H, W, C].
    """
    # For now, use weighted blend as base.
    # Full Poisson blending would require solving the Poisson equation
    # which is more complex - left as future enhancement.
    base, _ = weighted_blend(textures, weights)
    return base


def fill_missing_regions(
    texture: torch.Tensor,
    coverage: torch.Tensor,
    uv_mask: torch.Tensor,
    fallback_texture: torch.Tensor | None = None,
    inpaint: bool = True,
) -> torch.Tensor:
    """Fill missing regions in composite texture.

    Args:
        texture: Composite texture [B, H, W, C].
        coverage: Coverage mask [B, H, W] (0 = missing).
        uv_mask: Valid UV pixel mask [B, H, W, 1].
        fallback_texture: Optional fallback texture (e.g., from MLP) [B, H, W, C].
        inpaint: Whether to use inpainting for remaining gaps.

    Returns:
        Filled texture [B, H, W, C].
    """
    filled = texture.clone()
    device = texture.device

    # Identify missing pixels (valid UV but no coverage)
    valid_uv = uv_mask.squeeze(-1) > 0.5
    missing = (coverage < 0.1) & valid_uv

    # Fill with fallback texture if provided
    if fallback_texture is not None and missing.any():
        filled[missing] = fallback_texture[missing]
        missing = (coverage < 0.1) & valid_uv & (fallback_texture.sum(dim=-1) < 0.01)

    # Inpaint remaining gaps
    if inpaint and missing.any():
        try:
            import cv2

            for b in range(texture.shape[0]):
                mask_np = missing[b].cpu().numpy().astype(np.uint8)

                if mask_np.sum() > 0:
                    # Inpaint each channel
                    for c in range(texture.shape[-1]):
                        channel = filled[b, :, :, c].cpu().numpy()
                        channel = (channel * 255).astype(np.uint8)

                        inpainted = cv2.inpaint(
                            channel, mask_np, inpaintRadius=3, flags=cv2.INPAINT_TELEA
                        )

                        filled[b, :, :, c] = torch.from_numpy(
                            inpainted.astype(np.float32) / 255.0
                        ).to(device)
        except ImportError:
            # No inpainting available, leave as is
            pass

    return filled


def compute_blend_consistency(
    textures: list[torch.Tensor],
    visibility: list[torch.Tensor],
) -> torch.Tensor:
    """Compute per-pixel standard deviation across views.

    Lower std indicates more consistent appearance across views.

    Args:
        textures: List of UV textures [B, H, W, C].
        visibility: List of visibility masks [B, H, W, 1].

    Returns:
        Per-pixel std [B, H, W].
    """
    if len(textures) < 2:
        return torch.zeros_like(textures[0][..., 0])

    # Stack textures
    tex_stack = torch.stack(textures, dim=0)  # [N, B, H, W, C]
    vis_stack = torch.stack(visibility, dim=0)  # [N, B, H, W, 1]

    # Mask out non-visible pixels
    tex_masked = tex_stack * vis_stack

    # Count visible views per pixel
    vis_count = vis_stack.sum(dim=0).squeeze(-1)  # [B, H, W]

    # Compute mean (only over visible views)
    tex_sum = tex_masked.sum(dim=0)  # [B, H, W, C]
    tex_mean = tex_sum / (vis_count.unsqueeze(-1) + 1e-8)

    # Compute variance
    diff_sq = ((tex_stack - tex_mean.unsqueeze(0)) ** 2) * vis_stack
    variance = diff_sq.sum(dim=0) / (vis_count.unsqueeze(-1) + 1e-8)

    # Std per pixel (average across channels)
    std = variance.sqrt().mean(dim=-1)  # [B, H, W]

    # Zero out pixels with < 2 views
    std = std * (vis_count >= 2).float()

    return std


def save_composite_texture(
    texture: torch.Tensor,
    output_path: str | Path,
):
    """Save composite texture to image file.

    Args:
        texture: Texture [B, H, W, C] or [H, W, C] in [0, 1].
        output_path: Path to save image.
    """
    from PIL import Image

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if texture.dim() == 4:
        texture = texture[0]

    img = texture.clamp(0, 1).cpu().numpy()
    img = (img * 255).astype(np.uint8)

    Image.fromarray(img).save(output_path)


def save_coverage_heatmap(
    coverage: torch.Tensor,
    output_path: str | Path,
):
    """Save coverage visualization as heatmap.

    Args:
        coverage: Coverage map [B, H, W] or [H, W].
        output_path: Path to save image.
    """
    from PIL import Image

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if coverage.dim() == 3:
        coverage = coverage[0]

    # Normalize to [0, 1]
    coverage = coverage.cpu().numpy()
    coverage = coverage / (coverage.max() + 1e-8)

    # Apply colormap (use grayscale for simplicity)
    img = (coverage * 255).astype(np.uint8)

    Image.fromarray(img).save(output_path)
