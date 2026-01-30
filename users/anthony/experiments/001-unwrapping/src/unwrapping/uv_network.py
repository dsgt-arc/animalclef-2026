"""UV mapping network with Fourier positional encoding."""

import math

import torch
import torch.nn as nn


class FourierEncoding(nn.Module):
    """Fourier positional encoding layer.

    Maps input coordinates to higher dimensional space using sinusoidal functions:
    [sin(2^0 * π * x), cos(2^0 * π * x), sin(2^1 * π * x), cos(2^1 * π * x), ...]
    """

    def __init__(self, input_dim: int, num_frequencies: int = 10):
        """Initialize Fourier encoding.

        Args:
            input_dim: Number of input dimensions
            num_frequencies: Number of frequency octaves (L in the paper)
        """
        super().__init__()
        self.input_dim = input_dim
        self.num_frequencies = num_frequencies
        self.output_dim = input_dim + input_dim * 2 * num_frequencies

        # Precompute frequency multipliers: 2^k for k = 0, ..., L-1
        frequencies = 2.0 ** torch.arange(num_frequencies)
        self.register_buffer("frequencies", frequencies)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply Fourier encoding.

        Args:
            x: Input tensor of shape (..., input_dim)

        Returns:
            Encoded tensor of shape (..., output_dim)
        """
        # x has shape (..., input_dim)
        # frequencies has shape (L,)

        # Expand for broadcasting: (..., input_dim, 1) * (L,) -> (..., input_dim, L)
        x_freq = x.unsqueeze(-1) * self.frequencies * math.pi

        # Compute sin and cos: each has shape (..., input_dim, L)
        sin_features = torch.sin(x_freq)
        cos_features = torch.cos(x_freq)

        # Flatten: (..., input_dim * L) each
        sin_features = sin_features.flatten(-2)
        cos_features = cos_features.flatten(-2)

        # Concatenate: original x, sin, cos -> (..., input_dim + 2 * input_dim * L)
        encoded = torch.cat([x, sin_features, cos_features], dim=-1)

        return encoded


class UVMappingMLP(nn.Module):
    """MLP that maps pixel coordinates and normals to UV coordinates.

    Input: (x, y, nx, ny, nz) -> 5 dimensions
    After Fourier encoding: 5 + 2 * L * 5 dimensions
    Output: (u, v) -> 2 dimensions
    """

    def __init__(
        self,
        num_frequencies: int = 10,
        hidden_dim: int = 256,
        num_layers: int = 6,
    ):
        """Initialize UV mapping network.

        Args:
            num_frequencies: Number of Fourier encoding frequencies
            hidden_dim: Hidden layer dimension
            num_layers: Number of hidden layers
        """
        super().__init__()

        self.fourier_encoding = FourierEncoding(
            input_dim=5, num_frequencies=num_frequencies
        )
        input_dim = self.fourier_encoding.output_dim

        # Build MLP layers
        layers = []
        for i in range(num_layers):
            in_features = input_dim if i == 0 else hidden_dim
            layers.append(nn.Linear(in_features, hidden_dim))
            layers.append(nn.ReLU(inplace=True))

        # Output layer: hidden_dim -> 2 (u, v)
        layers.append(nn.Linear(hidden_dim, 2))

        self.mlp = nn.Sequential(*layers)

    def forward(self, coords: torch.Tensor, normals: torch.Tensor) -> torch.Tensor:
        """Map coordinates and normals to UV space.

        Args:
            coords: Pixel coordinates (x, y), normalized to [0, 1], shape (..., 2)
            normals: Surface normals (nx, ny, nz), shape (..., 3)

        Returns:
            UV coordinates, shape (..., 2)
        """
        # Concatenate inputs: (x, y, nx, ny, nz)
        x = torch.cat([coords, normals], dim=-1)

        # Apply Fourier encoding
        x = self.fourier_encoding(x)

        # Pass through MLP
        uv = self.mlp(x)

        return uv


def compute_isometry_loss(
    uv: torch.Tensor,
    coords: torch.Tensor,
    normals: torch.Tensor,
    neighbor_offsets: torch.Tensor,
    mask: torch.Tensor | None = None,
    clip_threshold: float = 10.0,
) -> torch.Tensor:
    """Compute isometry loss that preserves local distances.

    The loss encourages distances on the 3D surface (approximated using normals)
    to equal distances in UV space.

    Args:
        uv: UV coordinates of shape (N, 2)
        coords: Pixel coordinates of shape (N, 2)
        normals: Surface normals of shape (N, 3)
        neighbor_offsets: Pixel offsets to neighbors, shape (K, 2)
        mask: Optional mask for valid pixels, shape (H, W)
        clip_threshold: Threshold for clipping partial derivatives

    Returns:
        Scalar loss value
    """
    # This is a simplified isometry loss
    # Full implementation would compute local surface distances using normals

    # Compute gradients of UV w.r.t. pixel coordinates
    # Using finite differences with neighbors

    # For now, implement a basic smoothness + isometry approximation
    # The full loss from Jafarian et al. requires more complex computation

    device = uv.device
    n_points = uv.shape[0]

    if n_points < 2:
        # Return zero loss that still has gradient connection
        return (uv.sum() * 0.0).squeeze()

    # Sample random pairs of nearby points
    n_pairs = min(n_points * 4, 50000)
    idx1 = torch.randint(0, n_points, (n_pairs,), device=device)
    idx2 = torch.randint(0, n_points, (n_pairs,), device=device)

    # Compute distances in pixel space
    pixel_dist = torch.norm(coords[idx1] - coords[idx2], dim=-1)

    # Only consider nearby pixels (within ~5% of image diagonal)
    nearby_mask = pixel_dist < 0.1
    if nearby_mask.sum() == 0:
        # Return zero loss that still has gradient connection
        return (uv.sum() * 0.0).squeeze()

    idx1 = idx1[nearby_mask]
    idx2 = idx2[nearby_mask]
    pixel_dist = pixel_dist[nearby_mask]

    # Compute distances in UV space
    uv_dist = torch.norm(uv[idx1] - uv[idx2], dim=-1)

    # Compute "3D surface distance" approximation using normals
    # This is simplified - full version would integrate along surface
    normal_dot = (normals[idx1] * normals[idx2]).sum(dim=-1)
    # Higher curvature (different normals) means longer surface path
    curvature_factor = 1.0 + 0.5 * (1.0 - normal_dot.clamp(-1, 1))
    surface_dist = pixel_dist * curvature_factor

    # Isometry loss: UV distance should match surface distance (up to scale)
    # Use ratio to be scale-invariant
    ratio = uv_dist / (surface_dist + 1e-8)

    # Clip extreme ratios (partial derivative clipping)
    ratio = ratio.clamp(1.0 / clip_threshold, clip_threshold)

    # Loss: variance of the ratio (should be constant if isometric)
    loss = ratio.var()

    # Add regularization to prevent UV collapse
    uv_range = uv.max(dim=0).values - uv.min(dim=0).values
    collapse_penalty = torch.relu(0.1 - uv_range.min())

    return loss + collapse_penalty


def compute_smoothness_loss(
    uv: torch.Tensor,
    coords: torch.Tensor,
    clip_threshold: float = 10.0,
) -> torch.Tensor:
    """Compute smoothness loss for UV mapping.

    Encourages UV mapping to vary smoothly across the image.

    Args:
        uv: UV coordinates of shape (N, 2)
        coords: Pixel coordinates of shape (N, 2)
        clip_threshold: Threshold for clipping gradients

    Returns:
        Scalar loss value
    """
    device = uv.device
    n_points = uv.shape[0]

    if n_points < 2:
        # Return zero loss that still has gradient connection
        return (uv.sum() * 0.0).squeeze()

    # Sample random pairs
    n_pairs = min(n_points * 4, 50000)
    idx1 = torch.randint(0, n_points, (n_pairs,), device=device)
    idx2 = torch.randint(0, n_points, (n_pairs,), device=device)

    # Compute pixel distances
    pixel_diff = coords[idx1] - coords[idx2]
    pixel_dist = torch.norm(pixel_diff, dim=-1)

    # Only consider adjacent pixels
    adjacent_mask = (pixel_dist > 0) & (pixel_dist < 0.02)
    if adjacent_mask.sum() == 0:
        # Return zero loss that still has gradient connection
        return (uv.sum() * 0.0).squeeze()

    idx1 = idx1[adjacent_mask]
    idx2 = idx2[adjacent_mask]
    pixel_dist = pixel_dist[adjacent_mask]

    # Compute UV gradients
    uv_diff = uv[idx1] - uv[idx2]
    uv_grad = torch.norm(uv_diff, dim=-1) / (pixel_dist + 1e-8)

    # Clip extreme gradients
    uv_grad = uv_grad.clamp(0, clip_threshold)

    # Penalize large gradients (encourage smoothness)
    loss = (uv_grad**2).mean()

    return loss


class UVTrainer:
    """Trainer for per-image UV mapping network."""

    def __init__(
        self,
        num_frequencies: int = 10,
        hidden_dim: int = 256,
        num_layers: int = 6,
        learning_rate: float = 1e-3,
        clip_threshold: float = 10.0,
        device: str | None = None,
    ):
        """Initialize trainer.

        Args:
            num_frequencies: Fourier encoding frequencies
            hidden_dim: MLP hidden dimension
            num_layers: Number of MLP layers
            learning_rate: Initial learning rate
            clip_threshold: Gradient clipping threshold
            device: Device for training
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.learning_rate = learning_rate
        self.clip_threshold = clip_threshold

        self.model = UVMappingMLP(
            num_frequencies=num_frequencies,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
        ).to(self.device)

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.scheduler = None

    def setup_scheduler(self, total_epochs: int):
        """Setup cosine annealing LR scheduler.

        Args:
            total_epochs: Total training epochs
        """
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=total_epochs, eta_min=1e-6
        )

    def train_step(
        self,
        coords: torch.Tensor,
        normals: torch.Tensor,
        pretrain: bool = False,
    ) -> dict[str, float]:
        """Perform one training step.

        Args:
            coords: Pixel coordinates (N, 2), normalized to [0, 1]
            normals: Surface normals (N, 3)
            pretrain: If True, only use smoothness loss

        Returns:
            Dictionary of loss values
        """
        self.model.train()
        self.optimizer.zero_grad()

        # Forward pass
        uv = self.model(coords, normals)

        # Compute losses
        smoothness_loss = compute_smoothness_loss(uv, coords, self.clip_threshold)

        if pretrain:
            total_loss = smoothness_loss
            isometry_loss = torch.tensor(0.0)
        else:
            isometry_loss = compute_isometry_loss(
                uv,
                coords,
                normals,
                neighbor_offsets=torch.tensor([[1, 0], [0, 1]], device=self.device),
                clip_threshold=self.clip_threshold,
            )
            total_loss = isometry_loss + 0.1 * smoothness_loss

        # Backward pass
        total_loss.backward()
        self.optimizer.step()

        if self.scheduler is not None:
            self.scheduler.step()

        return {
            "total_loss": total_loss.item(),
            "isometry_loss": isometry_loss.item() if not pretrain else 0.0,
            "smoothness_loss": smoothness_loss.item(),
        }

    @torch.no_grad()
    def predict(
        self,
        coords: torch.Tensor,
        normals: torch.Tensor,
        chunk_size: int = 100_000,
    ) -> torch.Tensor:
        """Predict UV coordinates in chunks to avoid OOM on large images.

        Args:
            coords: Pixel coordinates (N, 2) or (H, W, 2)
            normals: Surface normals (N, 3) or (H, W, 3)
            chunk_size: Max pixels per forward pass

        Returns:
            UV coordinates with same shape as input
        """
        self.model.eval()

        original_shape = coords.shape[:-1]
        coords_flat = coords.reshape(-1, 2)
        normals_flat = normals.reshape(-1, 3)

        n = coords_flat.shape[0]
        if n <= chunk_size:
            uv_flat = self.model(coords_flat, normals_flat)
        else:
            chunks = []
            for i in range(0, n, chunk_size):
                uv_chunk = self.model(
                    coords_flat[i : i + chunk_size],
                    normals_flat[i : i + chunk_size],
                )
                chunks.append(uv_chunk)
            uv_flat = torch.cat(chunks, dim=0)

        return uv_flat.reshape(*original_shape, 2)

    def save(self, path: str):
        """Save model checkpoint."""
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
            },
            path,
        )

    def load(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
