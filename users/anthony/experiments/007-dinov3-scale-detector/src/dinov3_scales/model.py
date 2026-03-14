"""DINOv3 frozen backbone + convolutional decoder for scale detection."""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvUpsampleBlock(nn.Module):
    """Bilinear 2x upsample + Conv3x3 + BN + ReLU."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(self.up(x))))


class Dinov3ScaleDetector(nn.Module):
    """Frozen DINOv3 ViT-B/16 encoder with learnable conv decoder.

    Produces 2-channel output: density heatmap + radius map.
    The encoder outputs patch tokens at 1/16 resolution, which the decoder
    upsamples back to 1/1 through 4 upsample blocks (16x total).
    """

    def __init__(
        self,
        pretrained: str = "facebook/dinov3-vitb16-pretrain-lvd1689m",
        embed_dim: int = 768,
        patch_size: int = 16,
        out_channels: int = 2,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim

        # Load frozen DINOv3 backbone
        from transformers import AutoModel

        self.encoder = AutoModel.from_pretrained(pretrained)
        self.num_prefix_tokens = 1 + getattr(
            self.encoder.config, "num_register_tokens", 0
        )  # CLS + register tokens
        for param in self.encoder.parameters():
            param.requires_grad = False

        # Decoder: 4x upsample blocks (768 -> 256 -> 128 -> 64 -> 32)
        self.decoder = nn.Sequential(
            ConvUpsampleBlock(embed_dim, 256),
            ConvUpsampleBlock(256, 128),
            ConvUpsampleBlock(128, 64),
            ConvUpsampleBlock(64, 32),
        )
        self.head = nn.Conv2d(32, out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: (B, 3, H, W) input images. H and W must be divisible by patch_size.

        Returns:
            (B, 2, H, W) raw logits — channel 0 is density, channel 1 is radius.
        """
        B, C, H, W = x.shape
        h_patches = H // self.patch_size
        w_patches = W // self.patch_size

        # Extract patch tokens from frozen encoder, skipping CLS + register tokens
        with torch.no_grad():
            outputs = self.encoder(x)
            patch_tokens = outputs.last_hidden_state[:, self.num_prefix_tokens :, :]

        # Reshape to spatial grid: (B, n_patches, D) -> (B, D, h, w)
        features = patch_tokens.transpose(1, 2).reshape(
            B, self.embed_dim, h_patches, w_patches
        )

        # Decode to full resolution
        decoded = self.decoder(features)
        out = self.head(decoded)

        # Ensure output matches input spatial dims (handles rounding)
        if out.shape[2] != H or out.shape[3] != W:
            out = nn.functional.interpolate(
                out, size=(H, W), mode="bilinear", align_corners=False
            )

        return out


def build_model(
    pretrained: str = "facebook/dinov3-vitb16-pretrain-lvd1689m",
    **kwargs,
) -> Dinov3ScaleDetector:
    """Build DINOv3 scale detector model."""
    return Dinov3ScaleDetector(pretrained=pretrained, **kwargs)
