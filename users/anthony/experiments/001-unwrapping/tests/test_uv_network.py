"""Tests for UV mapping network."""

import torch


class TestFourierEncoding:
    """Tests for Fourier positional encoding."""

    def test_import(self):
        """Test module import."""
        from unwrapping.uv_network import FourierEncoding

        assert FourierEncoding is not None

    def test_output_dimensions(self):
        """Test output dimensions are correct."""
        from unwrapping.uv_network import FourierEncoding

        input_dim = 5
        num_frequencies = 10

        encoder = FourierEncoding(input_dim=input_dim, num_frequencies=num_frequencies)

        # Expected output: input_dim + 2 * input_dim * num_frequencies
        expected_output_dim = input_dim + 2 * input_dim * num_frequencies
        assert encoder.output_dim == expected_output_dim

        # Test forward pass
        x = torch.randn(100, input_dim)
        encoded = encoder(x)

        assert encoded.shape == (100, expected_output_dim)

    def test_batch_support(self):
        """Test encoding works with batch dimensions."""
        from unwrapping.uv_network import FourierEncoding

        encoder = FourierEncoding(input_dim=3, num_frequencies=5)

        # Test various batch shapes
        x1 = torch.randn(32, 3)
        x2 = torch.randn(8, 16, 3)
        x3 = torch.randn(4, 8, 16, 3)

        out1 = encoder(x1)
        out2 = encoder(x2)
        out3 = encoder(x3)

        assert out1.shape == (32, encoder.output_dim)
        assert out2.shape == (8, 16, encoder.output_dim)
        assert out3.shape == (4, 8, 16, encoder.output_dim)

    def test_deterministic(self):
        """Test encoding is deterministic."""
        from unwrapping.uv_network import FourierEncoding

        encoder = FourierEncoding(input_dim=5, num_frequencies=10)

        x = torch.randn(10, 5)
        out1 = encoder(x)
        out2 = encoder(x)

        assert torch.allclose(out1, out2)


class TestUVMappingMLP:
    """Tests for UV mapping MLP."""

    def test_import(self):
        """Test module import."""
        from unwrapping.uv_network import UVMappingMLP

        assert UVMappingMLP is not None

    def test_forward_pass(self):
        """Test forward pass produces correct output shape."""
        from unwrapping.uv_network import UVMappingMLP

        model = UVMappingMLP(num_frequencies=10, hidden_dim=256, num_layers=6)

        coords = torch.randn(100, 2)  # (x, y)
        normals = torch.randn(100, 3)  # (nx, ny, nz)

        uv = model(coords, normals)

        assert uv.shape == (100, 2)

    def test_gradient_flow(self):
        """Test gradients flow through the network."""
        from unwrapping.uv_network import UVMappingMLP

        model = UVMappingMLP(num_frequencies=10, hidden_dim=256, num_layers=6)

        coords = torch.randn(100, 2, requires_grad=True)
        normals = torch.randn(100, 3, requires_grad=True)

        uv = model(coords, normals)
        loss = uv.sum()
        loss.backward()

        # Check gradients exist and are not NaN/Inf
        assert coords.grad is not None
        assert normals.grad is not None
        assert not torch.isnan(coords.grad).any()
        assert not torch.isnan(normals.grad).any()
        assert not torch.isinf(coords.grad).any()
        assert not torch.isinf(normals.grad).any()

    def test_no_nan_output(self):
        """Test model doesn't produce NaN outputs."""
        from unwrapping.uv_network import UVMappingMLP

        model = UVMappingMLP()

        # Test with various input ranges
        coords1 = torch.randn(100, 2)
        normals1 = torch.randn(100, 3)

        coords2 = torch.rand(100, 2)  # [0, 1] range
        normals2 = torch.nn.functional.normalize(torch.randn(100, 3), dim=-1)

        out1 = model(coords1, normals1)
        out2 = model(coords2, normals2)

        assert not torch.isnan(out1).any()
        assert not torch.isnan(out2).any()


class TestLossFunctions:
    """Tests for loss functions."""

    def test_jacobian_isometry_loss(self):
        """Test Jacobian-based isometry loss returns normal and conformal terms."""
        from unwrapping.uv_network import UVMappingMLP, compute_jacobian_isometry_loss

        model = UVMappingMLP(num_frequencies=4, hidden_dim=32, num_layers=2)
        coords = torch.rand(64, 2, requires_grad=True)
        normals = torch.nn.functional.normalize(torch.randn(64, 3), dim=-1)

        uv = model(coords, normals)
        normal_loss, conformal_loss = compute_jacobian_isometry_loss(
            uv, coords, normals
        )

        assert normal_loss.ndim == 0
        assert conformal_loss.ndim == 0
        assert not torch.isnan(normal_loss)
        assert not torch.isnan(conformal_loss)
        assert normal_loss >= 0
        assert conformal_loss >= 0

    def test_jacobian_isometry_loss_gradient_flows(self):
        """Test that gradients flow from isometry loss back to model params."""
        from unwrapping.uv_network import UVMappingMLP, compute_jacobian_isometry_loss

        model = UVMappingMLP(num_frequencies=4, hidden_dim=32, num_layers=2)
        coords = torch.rand(32, 2, requires_grad=True)
        normals = torch.nn.functional.normalize(torch.randn(32, 3), dim=-1)

        uv = model(coords, normals)
        normal_loss, conformal_loss = compute_jacobian_isometry_loss(
            uv, coords, normals
        )
        loss = normal_loss + 0.1 * conformal_loss
        loss.backward()

        # Verify gradients reach model parameters
        grads_exist = [
            p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters()
        ]
        assert any(grads_exist), "No gradients reached model parameters"

    def test_proxy_loss(self):
        """Test proxy loss computation."""
        from unwrapping.uv_network import compute_proxy_loss

        uv = torch.randn(100, 2)
        proxy = torch.rand(100, 2)

        loss = compute_proxy_loss(uv, proxy)

        assert loss.ndim == 0
        assert not torch.isnan(loss)
        assert loss >= 0

        # Matching UVs should give zero loss
        proxy2 = torch.rand(50, 2)
        assert compute_proxy_loss(proxy2, proxy2).item() == 0.0

    def test_normal_direction_loss(self):
        """Test normal z-direction loss."""
        from unwrapping.uv_network import compute_normal_direction_loss

        # All normals pointing toward camera (positive z) -> zero loss
        normals_forward = torch.tensor([[0.0, 0.0, 1.0], [0.1, 0.2, 0.5]])
        assert compute_normal_direction_loss(normals_forward).item() == 0.0

        # Normals pointing away (negative z) -> positive loss
        normals_backward = torch.tensor([[0.0, 0.0, -1.0], [0.1, 0.2, -0.5]])
        assert compute_normal_direction_loss(normals_backward).item() > 0


class TestUVTrainer:
    """Tests for UV trainer."""

    def test_initialization(self):
        """Test trainer initialization."""
        from unwrapping.uv_network import UVTrainer

        trainer = UVTrainer(device="cpu")

        assert trainer.model is not None
        assert trainer.optimizer is not None

    def test_train_step(self):
        """Test single training step."""
        from unwrapping.uv_network import UVTrainer

        trainer = UVTrainer(device="cpu")

        coords = torch.rand(100, 2)
        normals = torch.nn.functional.normalize(torch.randn(100, 3), dim=-1)

        proxy_uv = torch.rand(100, 2)

        # Pretrain step (proxy loss only)
        loss_dict = trainer.train_step(
            coords, normals, proxy_uv=proxy_uv, pretrain=True
        )
        assert "total_loss" in loss_dict
        assert "proxy_loss" in loss_dict

        # Main training step (requires grad for Jacobian)
        coords_grad = torch.rand(100, 2, requires_grad=True)
        normals_grad = torch.nn.functional.normalize(torch.randn(100, 3), dim=-1)
        proxy_grad = torch.rand(100, 2)
        loss_dict = trainer.train_step(
            coords_grad, normals_grad, proxy_uv=proxy_grad, pretrain=False
        )
        assert "total_loss" in loss_dict
        assert "isometry_loss" in loss_dict
        assert "conformal_loss" in loss_dict
        assert "proxy_loss" in loss_dict
        assert "normal_z_loss" in loss_dict

    def test_predict(self):
        """Test prediction."""
        from unwrapping.uv_network import UVTrainer

        trainer = UVTrainer(device="cpu")

        coords = torch.rand(100, 2)
        normals = torch.nn.functional.normalize(torch.randn(100, 3), dim=-1)

        uv = trainer.predict(coords, normals)

        assert uv.shape == (100, 2)
        assert not torch.isnan(uv).any()

    def test_predict_grid(self):
        """Test prediction on a grid (image-shaped input)."""
        from unwrapping.uv_network import UVTrainer

        trainer = UVTrainer(device="cpu")

        # Simulate image-shaped input
        coords = torch.rand(64, 64, 2)
        normals = torch.randn(64, 64, 3)
        normals = torch.nn.functional.normalize(normals, dim=-1)

        uv = trainer.predict(coords, normals)

        assert uv.shape == (64, 64, 2)

    def test_save_load(self, tmp_path):
        """Test checkpoint save and load."""
        from unwrapping.uv_network import UVTrainer

        trainer1 = UVTrainer(device="cpu")

        # Do a training step to modify weights
        coords = torch.rand(100, 2)
        normals = torch.randn(100, 3)
        trainer1.train_step(coords, normals, pretrain=True)

        # Save
        ckpt_path = tmp_path / "test_checkpoint.pt"
        trainer1.save(str(ckpt_path))

        # Load into new trainer
        trainer2 = UVTrainer(device="cpu")
        trainer2.load(str(ckpt_path))

        # Check weights match
        for p1, p2 in zip(trainer1.model.parameters(), trainer2.model.parameters()):
            assert torch.allclose(p1, p2)
