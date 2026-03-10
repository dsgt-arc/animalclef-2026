"""UNet model for scale detection via density map regression."""

from __future__ import annotations

import segmentation_models_pytorch as smp
import torch.nn as nn


def build_model(
    encoder_name: str = "resnet34",
    encoder_weights: str | None = "imagenet",
    in_channels: int = 3,
    out_channels: int = 2,
    freeze_encoder: bool = False,
) -> nn.Module:
    """Build a UNet model for scale heatmap + radius regression.

    Args:
        encoder_name: Backbone encoder name (e.g. "resnet34").
        encoder_weights: Pretrained weights (e.g. "imagenet") or None.
        in_channels: Number of input channels.
        out_channels: Number of output channels (2: heatmap + radius).
        freeze_encoder: If True, freeze all encoder params except layer4.

    Returns:
        smp.Unet model (no activation — raw logits).
    """
    model = smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=out_channels,
        activation=None,
    )

    if freeze_encoder:
        for param in model.encoder.parameters():
            param.requires_grad = False
        # Unfreeze layer4 for fine-tuning
        for param in model.encoder.layer4.parameters():
            param.requires_grad = True

    return model
