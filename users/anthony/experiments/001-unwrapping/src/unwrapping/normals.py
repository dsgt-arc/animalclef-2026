"""Surface normal estimation using Metric3Dv2."""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


class NormalEstimator:
    """Wrapper for Metric3Dv2 surface normal estimation."""

    def __init__(
        self,
        model_name: str = "metric3d_vit_small",
        device: str | None = None,
    ):
        """Initialize the normal estimator.

        Args:
            model_name: Metric3D model variant (metric3d_vit_small, metric3d_vit_large, etc.)
            device: Device to run inference on. Defaults to CUDA if available.
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        self._model = None

    @property
    def model(self):
        """Lazy load the model on first use."""
        if self._model is None:
            self._model = torch.hub.load(
                "yvanyin/metric3d", self.model_name, pretrain=True
            )
            self._model = self._model.to(self.device)
            self._model.eval()
        return self._model

    def _pad_to_canonical(
        self, image: torch.Tensor, canonical_size: tuple[int, int] = (616, 1064)
    ) -> tuple[torch.Tensor, dict]:
        """Pad image to canonical input size for Metric3Dv2.

        Args:
            image: Input image tensor of shape (C, H, W)
            canonical_size: Target size (H, W) for the model

        Returns:
            Padded image tensor and padding info for unpadding
        """
        _, h, w = image.shape
        target_h, target_w = canonical_size

        # Compute scale to fit within canonical size while preserving aspect ratio
        scale = min(target_h / h, target_w / w)
        new_h, new_w = int(h * scale), int(w * scale)

        # Resize image
        image_resized = F.interpolate(
            image.unsqueeze(0),
            size=(new_h, new_w),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)

        # Pad to canonical size
        pad_h = target_h - new_h
        pad_w = target_w - new_w
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left

        image_padded = F.pad(
            image_resized,
            (pad_left, pad_right, pad_top, pad_bottom),
            mode="constant",
            value=0,
        )

        padding_info = {
            "original_size": (h, w),
            "scaled_size": (new_h, new_w),
            "pad_top": pad_top,
            "pad_left": pad_left,
            "scale": scale,
        }

        return image_padded, padding_info

    def _unpad_normals(self, normals: torch.Tensor, padding_info: dict) -> torch.Tensor:
        """Remove padding and resize normals back to original image size.

        Args:
            normals: Normal map tensor of shape (3, H, W)
            padding_info: Padding information from _pad_to_canonical

        Returns:
            Normal map at original image resolution
        """
        # Remove padding
        pad_top = padding_info["pad_top"]
        pad_left = padding_info["pad_left"]
        new_h, new_w = padding_info["scaled_size"]

        normals_cropped = normals[
            :, pad_top : pad_top + new_h, pad_left : pad_left + new_w
        ]

        # Resize back to original size
        original_h, original_w = padding_info["original_size"]
        normals_resized = F.interpolate(
            normals_cropped.unsqueeze(0),
            size=(original_h, original_w),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)

        # Re-normalize to unit vectors
        normals_resized = F.normalize(normals_resized, dim=0)

        return normals_resized

    def _depth_to_normals(self, depth: torch.Tensor) -> torch.Tensor:
        """Compute surface normals from depth map using gradients.

        Args:
            depth: Depth map of shape (B, 1, H, W)

        Returns:
            Normal map of shape (B, 3, H, W)
        """
        # Compute spatial gradients
        # dz/dx and dz/dy
        depth_squeezed = depth.squeeze(1)  # (B, H, W)

        # Sobel-like gradient computation
        dz_dx = torch.zeros_like(depth_squeezed)
        dz_dy = torch.zeros_like(depth_squeezed)

        # Central differences for interior, forward/backward at edges
        dz_dx[:, :, 1:-1] = (depth_squeezed[:, :, 2:] - depth_squeezed[:, :, :-2]) / 2
        dz_dx[:, :, 0] = depth_squeezed[:, :, 1] - depth_squeezed[:, :, 0]
        dz_dx[:, :, -1] = depth_squeezed[:, :, -1] - depth_squeezed[:, :, -2]

        dz_dy[:, 1:-1, :] = (depth_squeezed[:, 2:, :] - depth_squeezed[:, :-2, :]) / 2
        dz_dy[:, 0, :] = depth_squeezed[:, 1, :] - depth_squeezed[:, 0, :]
        dz_dy[:, -1, :] = depth_squeezed[:, -1, :] - depth_squeezed[:, -2, :]

        # Normal = (-dz/dx, -dz/dy, 1) normalized
        normals = torch.stack([-dz_dx, -dz_dy, torch.ones_like(dz_dx)], dim=1)
        normals = F.normalize(normals, dim=1)

        return normals

    @torch.no_grad()
    def estimate(
        self,
        image: np.ndarray | Image.Image | torch.Tensor,
        canonical_size: tuple[int, int] = (616, 1064),
    ) -> np.ndarray:
        """Estimate surface normals from an image.

        Args:
            image: Input image as numpy array (H, W, 3), PIL Image, or torch tensor (C, H, W)
            canonical_size: Canonical input size for Metric3Dv2

        Returns:
            Surface normals as numpy array of shape (H, W, 3)
        """
        # Convert to tensor if needed
        if isinstance(image, Image.Image):
            image = np.array(image)
        if isinstance(image, np.ndarray):
            # Normalize to [0, 1] and convert to (C, H, W)
            if image.dtype == np.uint8:
                image = image.astype(np.float32) / 255.0
            image = torch.from_numpy(image).permute(2, 0, 1)

        image = image.to(self.device)

        # Pad to canonical size
        image_padded, padding_info = self._pad_to_canonical(image, canonical_size)

        # Add batch dimension and run inference
        image_batch = image_padded.unsqueeze(0)

        # Run Metric3Dv2 inference
        output = self.model.inference({"input": image_batch})

        # Extract normals (shape: B, 3, H, W)
        # Handle different output formats from Metric3D versions
        normals = None
        if isinstance(output, dict):
            if "prediction_normal" in output:
                normals = output["prediction_normal"][:, :3, :, :]
            elif "normal_out" in output:
                normals = output["normal_out"][:, :3, :, :]
            else:
                # Compute normals from depth if available
                depth = output.get("prediction", output.get("depth", None))
                if depth is not None:
                    normals = self._depth_to_normals(depth)
        elif isinstance(output, tuple):
            # Try to find 3-channel output (normals) vs 1-channel (depth)
            depth_tensor = None
            for out in output:
                # Handle both tensor and dict elements in tuple
                if isinstance(out, dict):
                    if "prediction_normal" in out:
                        normals = out["prediction_normal"][:, :3, :, :]
                        break
                    elif "normal_out" in out:
                        normals = out["normal_out"][:, :3, :, :]
                        break
                    elif depth_tensor is None:
                        depth_tensor = out.get("prediction", out.get("depth", None))
                elif hasattr(out, "shape"):
                    if out.shape[1] == 3:
                        normals = out[:, :3, :, :]
                        break
                    elif out.shape[1] == 1 and depth_tensor is None:
                        depth_tensor = out
            if normals is None and depth_tensor is not None:
                normals = self._depth_to_normals(depth_tensor)
        else:
            if output.shape[1] >= 3:
                normals = output[:, :3, :, :]
            else:
                normals = self._depth_to_normals(output)

        normals = normals.squeeze(0)  # Remove batch dim

        # Unpad and resize
        normals = self._unpad_normals(normals, padding_info)

        # Convert to numpy (H, W, 3)
        normals_np = normals.permute(1, 2, 0).cpu().numpy()

        return normals_np

    def estimate_and_save(
        self,
        image_path: str | Path,
        output_path: str | Path,
        canonical_size: tuple[int, int] = (616, 1064),
    ) -> np.ndarray:
        """Estimate normals from an image file and save to disk.

        Args:
            image_path: Path to input image
            output_path: Path to save normals (.npy file)
            canonical_size: Canonical input size for Metric3Dv2

        Returns:
            Surface normals as numpy array
        """
        image = Image.open(image_path).convert("RGB")
        normals = self.estimate(image, canonical_size)

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(output_path, normals)

        return normals


def load_normals(path: str | Path) -> np.ndarray:
    """Load cached normals from disk.

    Args:
        path: Path to .npy file

    Returns:
        Surface normals as numpy array of shape (H, W, 3)
    """
    return np.load(path)


def visualize_normals(normals: np.ndarray) -> np.ndarray:
    """Convert surface normals to RGB visualization.

    Maps normal components [-1, 1] to RGB [0, 255].

    Args:
        normals: Surface normals of shape (H, W, 3)

    Returns:
        RGB image as uint8 array of shape (H, W, 3)
    """
    # Map from [-1, 1] to [0, 1]
    normals_vis = (normals + 1.0) / 2.0
    # Clip and convert to uint8
    normals_vis = np.clip(normals_vis * 255, 0, 255).astype(np.uint8)
    return normals_vis
