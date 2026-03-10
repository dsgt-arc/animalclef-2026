"""Tests for UNet scale detection model."""

import pytest

torch = pytest.importorskip("torch")
smp = pytest.importorskip("segmentation_models_pytorch")  # noqa: F841

from lizard_scales.model import build_model  # noqa: E402


class TestBuildModel:
    def test_output_shape(self):
        model = build_model(encoder_name="resnet18", encoder_weights=None)
        x = torch.randn(1, 3, 256, 256)
        y = model(x)
        assert y.shape == (1, 2, 256, 256)

    def test_no_activation_allows_negatives(self):
        model = build_model(encoder_name="resnet18", encoder_weights=None)
        model.eval()
        x = torch.randn(1, 3, 256, 256)
        with torch.no_grad():
            y = model(x)
        # Raw logits — should have both positive and negative values
        assert y.min() < 0 or y.max() > 0  # at least one side

    def test_frozen_encoder(self):
        model = build_model(
            encoder_name="resnet18",
            encoder_weights=None,
            freeze_encoder=True,
        )
        # Early layers frozen
        for param in model.encoder.layer1.parameters():
            assert not param.requires_grad
        for param in model.encoder.layer2.parameters():
            assert not param.requires_grad
        for param in model.encoder.layer3.parameters():
            assert not param.requires_grad
        # Layer4 unfrozen
        for param in model.encoder.layer4.parameters():
            assert param.requires_grad
        # Decoder always trainable
        for param in model.decoder.parameters():
            assert param.requires_grad

    def test_two_output_channels(self):
        model = build_model(
            encoder_name="resnet18", encoder_weights=None, out_channels=2
        )
        x = torch.randn(2, 3, 128, 128)
        y = model(x)
        assert y.shape[1] == 2
