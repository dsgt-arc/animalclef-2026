"""UV mapping network with Fourier positional encoding.

Loss functions follow Jafarian et al. "Normal-guided UV Mapping" (CVPR 2023),
with the Algasov gradient-clipping modification.
"""

import math

import torch
import torch.autograd as autograd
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


class SirenLayer(nn.Module):
    """Single SIREN layer: Linear + sin activation with proper init."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        is_first: bool = False,
        omega_0: float = 30.0,
    ):
        super().__init__()
        self.omega_0 = omega_0
        self.linear = nn.Linear(in_features, out_features)

        # SIREN weight initialization (Sitzmann et al. 2020)
        with torch.no_grad():
            if is_first:
                self.linear.weight.uniform_(-1 / in_features, 1 / in_features)
            else:
                bound = math.sqrt(6 / in_features) / omega_0
                self.linear.weight.uniform_(-bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.omega_0 * self.linear(x))


class UVMappingSIREN(nn.Module):
    """SIREN network for UV mapping.

    Uses sinusoidal activations throughout, giving analytically smooth
    derivatives -- ideal for Jacobian-based isometry loss. No separate
    Fourier encoding needed since SIREN implicitly learns frequencies.

    Input: (x, y, nx, ny, nz) -> 5 dimensions
    Output: (u, v) -> 2 dimensions
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 6,
        omega_0: float = 30.0,
    ):
        super().__init__()
        input_dim = 5

        layers = []
        for i in range(num_layers):
            in_features = input_dim if i == 0 else hidden_dim
            layers.append(
                SirenLayer(in_features, hidden_dim, is_first=(i == 0), omega_0=omega_0)
            )

        self.layers = nn.ModuleList(layers)

        # Linear output (no activation)
        self.output_layer = nn.Linear(hidden_dim, 2)
        with torch.no_grad():
            bound = math.sqrt(6 / hidden_dim) / omega_0
            self.output_layer.weight.uniform_(-bound, bound)

    def forward(self, coords: torch.Tensor, normals: torch.Tensor) -> torch.Tensor:
        x = torch.cat([coords, normals], dim=-1)
        for layer in self.layers:
            x = layer(x)
        return self.output_layer(x)


def compute_jacobian_isometry_loss(
    uv: torch.Tensor,
    coords: torch.Tensor,
    normals: torch.Tensor,
    clip_threshold: float = 10.0,
) -> torch.Tensor:
    """Jacobian-based isometry loss from Jafarian et al. (CVPR 2023).

    Combines two terms derived from the Jacobian of g: (x,y) -> (u,v):

    1. **Normal constraint** (from cross-product): (1/det(J) - Nz)^2
       Under orthographic projection, the z-component of f_u x f_v = 1/det(J),
       which should equal the surface normal's z-component.

    2. **Conformal regularization**: (sigma1 - sigma2)^2
       Encourages the singular values of J to be equal, preventing shearing.
       Computed efficiently as (||col1||^2 - ||col2||^2)^2 + 4*(col1·col2)^2,
       which equals (sigma1^2 - sigma2^2)^2.

    Args:
        uv: UV coordinates of shape (N, 2), from a forward pass where
            coords has requires_grad=True.
        coords: Pixel coordinates of shape (N, 2) with requires_grad=True.
        normals: Surface normals of shape (N, 3).
        clip_threshold: Clamp magnitude for Jacobian entries.

    Returns:
        Scalar loss value.
    """
    # 1. Jacobian of g:(x,y)->(u,v) via autograd
    du_dxy = autograd.grad(uv[:, 0].sum(), coords, create_graph=True)[0]  # (N, 2)
    dv_dxy = autograd.grad(uv[:, 1].sum(), coords, create_graph=True)[0]  # (N, 2)

    # 2. Clip partials (Algasov modification for stability)
    du_dxy = du_dxy.clamp(-clip_threshold, clip_threshold)
    dv_dxy = dv_dxy.clamp(-clip_threshold, clip_threshold)

    # 3. Normal constraint: (1/det(J) - Nz)^2
    det = du_dxy[:, 0] * dv_dxy[:, 1] - du_dxy[:, 1] * dv_dxy[:, 0]
    det_safe = torch.sign(det) * det.abs().clamp(min=0.01)
    cross_z = 1.0 / det_safe
    nz = normals[:, 2]
    normal_loss = ((cross_z - nz) ** 2).clamp(max=100.0).mean()

    # 4. Conformal regularization: penalize singular value asymmetry of J
    #    J columns: col1 = (du/dx, dv/dx), col2 = (du/dy, dv/dy)
    col1_sq = du_dxy[:, 0] ** 2 + dv_dxy[:, 0] ** 2  # ||col1||^2
    col2_sq = du_dxy[:, 1] ** 2 + dv_dxy[:, 1] ** 2  # ||col2||^2
    dot = du_dxy[:, 0] * du_dxy[:, 1] + dv_dxy[:, 0] * dv_dxy[:, 1]  # col1·col2
    conformal_loss = ((col1_sq - col2_sq) ** 2 + 4.0 * dot**2).mean()

    return normal_loss, conformal_loss


def compute_proxy_loss(
    uv: torch.Tensor,
    proxy_uv: torch.Tensor,
) -> torch.Tensor:
    """Proxy loss: encourage UV to match a reference UV mapping.

    L_prox = ||g(x) - u_proxy(x)||^2

    When proxy_uv comes from LSCM (or Laplacian), this anchors the MLP to a
    geometrically meaningful reference, analogous to how Jafarian et al. use
    DensePose as a proxy.

    Args:
        uv: Predicted UV coordinates of shape (N, 2).
        proxy_uv: Reference UV coordinates of shape (N, 2).

    Returns:
        Scalar loss value.
    """
    return ((uv - proxy_uv) ** 2).sum(dim=-1).mean()


def compute_normal_direction_loss(
    normals: torch.Tensor,
) -> torch.Tensor:
    """Penalise inward-facing normals.

    L_z = mean(max(0, -N_z))

    Encourages surface normals to point toward the camera (positive z).

    Args:
        normals: Surface normals of shape (N, 3).

    Returns:
        Scalar loss value.
    """
    return torch.relu(-normals[:, 2]).mean()


class UVTrainer:
    """Trainer for per-image UV mapping network."""

    def __init__(
        self,
        num_frequencies: int = 10,
        hidden_dim: int = 256,
        num_layers: int = 6,
        learning_rate: float = 1e-4,
        clip_threshold: float = 10.0,
        lambda_prox: float = 0.2,
        lambda_z: float = 0.01,
        lambda_conformal: float = 0.1,
        architecture: str = "fourier",
        device: str | None = None,
    ):
        """Initialize trainer.

        Args:
            num_frequencies: Fourier encoding frequencies (fourier arch only)
            hidden_dim: MLP hidden dimension
            num_layers: Number of MLP layers
            learning_rate: Initial learning rate
            clip_threshold: Gradient clipping threshold
            lambda_prox: Weight for proxy loss
            lambda_z: Weight for normal direction loss
            lambda_conformal: Weight for conformal regularization
            architecture: "fourier" (ReLU+Fourier) or "siren"
            device: Device for training
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.learning_rate = learning_rate
        self.clip_threshold = clip_threshold
        self.lambda_prox = lambda_prox
        self.lambda_z = lambda_z
        self.lambda_conformal = lambda_conformal

        if architecture == "siren":
            self.model = UVMappingSIREN(
                hidden_dim=hidden_dim,
                num_layers=num_layers,
            ).to(self.device)
        else:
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
        proxy_uv: torch.Tensor | None = None,
        pretrain: bool = False,
    ) -> dict[str, float]:
        """Perform one training step.

        Pretrain phase uses only proxy loss (LSCM/Laplacian anchor).
        Main phase uses L_iso + lambda_prox * L_prox + lambda_z * L_z.

        Args:
            coords: Pixel coordinates (N, 2), normalized to [0, 1].
                Must have requires_grad=True for the main phase.
            normals: Surface normals (N, 3)
            proxy_uv: Reference UV coordinates (N, 2) from LSCM/Laplacian.
                Falls back to coords (identity) if not provided.
            pretrain: If True, only use proxy loss

        Returns:
            Dictionary of loss values
        """
        self.model.train()
        self.optimizer.zero_grad()

        # Forward pass
        uv = self.model(coords, normals)

        # Proxy loss (used in both phases)
        proxy_target = proxy_uv if proxy_uv is not None else coords
        proxy_loss = compute_proxy_loss(uv, proxy_target)

        if pretrain:
            total_loss = proxy_loss
            iso_loss_val = 0.0
            conf_loss_val = 0.0
            nz_loss_val = 0.0
        else:
            normal_loss, conformal_loss = compute_jacobian_isometry_loss(
                uv, coords, normals, self.clip_threshold
            )
            nz_loss = compute_normal_direction_loss(normals)
            total_loss = (
                normal_loss
                + self.lambda_conformal * conformal_loss
                + self.lambda_prox * proxy_loss
                + self.lambda_z * nz_loss
            )
            iso_loss_val = normal_loss.item()
            conf_loss_val = conformal_loss.item()
            nz_loss_val = nz_loss.item()

        # Backward pass
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()

        if self.scheduler is not None:
            self.scheduler.step()

        return {
            "total_loss": total_loss.item(),
            "isometry_loss": iso_loss_val,
            "conformal_loss": conf_loss_val,
            "proxy_loss": proxy_loss.item(),
            "normal_z_loss": nz_loss_val,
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
