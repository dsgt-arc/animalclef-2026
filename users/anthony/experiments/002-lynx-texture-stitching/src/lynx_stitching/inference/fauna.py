"""Fauna 3D inference wrapper."""

import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image


@contextmanager
def working_directory(path: Path):
    """Context manager to temporarily change working directory."""
    old_cwd = os.getcwd()
    try:
        os.chdir(path)
        yield
    finally:
        os.chdir(old_cwd)


class FaunaInference:
    """Wrapper for Fauna 3D reconstruction inference."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        config_path: str | Path | None = None,
        device: str | None = None,
    ):
        """Initialize Fauna inference.

        Args:
            checkpoint_path: Path to Fauna checkpoint file.
            config_path: Path to Fauna config file. Uses default if None.
            device: Device to run inference on.
        """
        self.checkpoint_path = Path(checkpoint_path)
        self.config_path = config_path
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self._model = None
        self._ctx = None

    def _setup_fauna_path(self):
        """Add Fauna to Python path."""
        # Path: inference/fauna.py -> inference -> lynx_stitching -> src -> 002-lynx-texture-stitching
        #       -> experiments -> anthony -> users -> animalclef-2026
        fauna_root = Path(__file__).parents[7] / "vendor" / "3DAnimals"
        if str(fauna_root) not in sys.path:
            sys.path.insert(0, str(fauna_root))

    def _load_config(self, config_path: Path | None = None):
        """Load Fauna config using Hydra compose API.

        Args:
            config_path: Optional path to config file. If None, uses default.

        Returns:
            Composed OmegaConf config with all defaults resolved.
        """
        from hydra import compose, initialize_config_dir
        from hydra.core.global_hydra import GlobalHydra

        # Get config directory
        fauna_root = Path(__file__).parents[7] / "vendor" / "3DAnimals"
        config_dir = fauna_root / "config"

        # Determine config name
        if config_path:
            config_name = Path(config_path).stem
        else:
            config_name = "test_fauna"

        # Clear any existing Hydra instance
        GlobalHydra.instance().clear()

        # Initialize and compose config
        with initialize_config_dir(config_dir=str(config_dir), version_base=None):
            cfg = compose(config_name=config_name)

        return cfg

    @property
    def fauna_root(self) -> Path:
        """Get the Fauna root directory."""
        return Path(__file__).parents[7] / "vendor" / "3DAnimals"

    @property
    def model(self):
        """Lazy-load the Fauna model."""
        if self._model is None:
            self._setup_fauna_path()

            from model import build_model
            from model.utils.misc import setup_runtime

            # Load config using Hydra compose
            cfg = self._load_config(self.config_path)

            # Setup runtime
            self.device = setup_runtime(cfg)

            # Build model from Fauna directory (required for loading tets data)
            with working_directory(self.fauna_root):
                self._model = build_model(cfg.model)

            # Load checkpoint (weights_only=False for legacy Fauna checkpoints)
            cp = torch.load(
                self.checkpoint_path, map_location=self.device, weights_only=False
            )
            self._model.load_model_state(cp)
            self._model.to(self.device)
            self._model.set_eval()

            self._epoch = cp.get("epoch", 999)
            self._total_iter = cp.get("total_iter", 999999)
            self._cfg = cfg

        return self._model

    @property
    def ctx(self):
        """Get or create nvdiffrast context."""
        if self._ctx is None:
            import nvdiffrast.torch as dr

            self._ctx = dr.RasterizeCudaContext()
        return self._ctx

    def load_image(self, rgb_path: str | Path) -> torch.Tensor:
        """Load and preprocess an image for Fauna.

        Args:
            rgb_path: Path to RGB image (expects *_rgb.png naming).

        Returns:
            Preprocessed image tensor [1, 1, 3, H, W].
        """
        image = Image.open(rgb_path).convert("RGB")
        tensor = T.ToTensor()(image)  # [3, H, W]

        # Resize to expected input size
        in_size = self._cfg.dataset.in_image_size if hasattr(self, "_cfg") else 256
        tensor = torch.nn.functional.interpolate(
            tensor.unsqueeze(0),
            size=(in_size, in_size),
            mode="bilinear",
            align_corners=False,
        )

        # Add frame dimension for Fauna [B, T, C, H, W]
        tensor = tensor.unsqueeze(1)

        return tensor.to(self.device)

    @torch.no_grad()
    def infer(self, image: torch.Tensor) -> dict[str, Any]:
        """Run Fauna inference on an image.

        Args:
            image: Preprocessed image tensor [1, 1, 3, H, W].

        Returns:
            Dictionary containing:
                - shape: Mesh with v_pos, v_tex, t_pos_idx, t_tex_idx, material
                - prior_shape: Base canonical mesh
                - pose: 12-parameter pose
                - mvp, w2c, campos: Camera parameters
                - texture_pred: Texture MLP
                - im_features: Image features
                - light: Predicted lighting
                - deform: Per-image deformation
                - all_arti_params: Articulation parameters
        """
        model = self.model

        # Run base network
        prior_shape, dino_pred, bank_embedding = model.netBase(
            total_iter=self._total_iter,
            is_training=False,
            batch=[image],
            bank_enc=model.netInstance.netEncoder,
        )

        # Run instance network
        (
            shape,
            pose_raw,
            pose,
            mvp,
            w2c,
            campos,
            texture_pred,
            im_features,
            deform,
            all_arti_params,
            light,
            forward_aux,
        ) = model.netInstance(
            image, prior_shape, self._epoch, self._total_iter, is_training=False
        )

        # Get class embedding
        class_vector = bank_embedding[0]

        return {
            "shape": shape,
            "prior_shape": prior_shape,
            "pose": pose,
            "pose_raw": pose_raw,
            "mvp": mvp,
            "w2c": w2c,
            "campos": campos,
            "texture_pred": texture_pred,
            "im_features": im_features,
            "deform": deform,
            "all_arti_params": all_arti_params,
            "light": light,
            "class_vector": class_vector,
            "dino_pred": dino_pred,
        }

    def render(
        self,
        outputs: dict[str, Any],
        render_modes: list[str] | None = None,
        resolution: tuple[int, int] = (256, 256),
    ) -> dict[str, torch.Tensor]:
        """Render the reconstructed mesh.

        Args:
            outputs: Inference outputs from infer().
            render_modes: List of render modes (e.g., ["shaded", "kd"]).
            resolution: Render resolution.

        Returns:
            Dictionary of rendered images.
        """
        if render_modes is None:
            render_modes = ["shaded"]

        model = self.model

        results = model.render(
            render_modes,
            outputs["shape"],
            outputs["texture_pred"],
            outputs["mvp"],
            outputs["w2c"],
            outputs["campos"],
            resolution,
            im_features=outputs["im_features"],
            light=outputs["light"],
            prior_shape=outputs["prior_shape"],
            dino_net=outputs["dino_pred"],
            spp=4,
            num_frames=1,
            class_vector=outputs["class_vector"][None, :].expand(1, -1),
        )

        return dict(zip(render_modes, results))

    def save_mesh_obj(
        self,
        shape,
        output_path: str | Path,
        texture_path: str | Path | None = None,
        compress: bool = True,
    ):
        """Save mesh to OBJ file (optionally gzip compressed).

        Args:
            shape: Mesh from inference outputs.
            output_path: Path to save OBJ file. If compress=True and path doesn't
                end in .gz, it will be added automatically.
            texture_path: Optional path to save texture image (unused, for API compat).
            compress: If True, save as gzip-compressed .obj.gz (default: True).
        """
        import gzip

        output_path = Path(output_path)
        if compress and not output_path.suffix == ".gz":
            output_path = output_path.with_suffix(output_path.suffix + ".gz")
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Extract mesh data (detach from autograd graph)
        v_pos = shape.v_pos[0].detach().cpu().numpy()
        v_tex = (
            shape.v_tex[0].detach().cpu().numpy() if shape.v_tex is not None else None
        )
        t_pos_idx = shape.t_pos_idx[0].detach().cpu().numpy()
        t_tex_idx = (
            shape.t_tex_idx[0].detach().cpu().numpy()
            if shape.t_tex_idx is not None
            else None
        )

        # Write OBJ file (compressed or plain)
        open_fn = gzip.open if compress else open
        mode = "wt" if compress else "w"
        with open_fn(output_path, mode) as f:
            # Write vertices
            for v in v_pos:
                f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")

            # Write texture coordinates if available
            if v_tex is not None:
                for vt in v_tex:
                    f.write(f"vt {vt[0]:.6f} {vt[1]:.6f}\n")

            # Write faces (OBJ uses 1-indexed)
            if v_tex is not None and t_tex_idx is not None:
                for fp, ft in zip(t_pos_idx, t_tex_idx):
                    f.write(
                        f"f {fp[0] + 1}/{ft[0] + 1} {fp[1] + 1}/{ft[1] + 1} {fp[2] + 1}/{ft[2] + 1}\n"
                    )
            else:
                for fp in t_pos_idx:
                    f.write(f"f {fp[0] + 1} {fp[1] + 1} {fp[2] + 1}\n")

    def save_pose(self, pose: torch.Tensor, output_path: str | Path):
        """Save pose parameters to text file.

        Args:
            pose: Pose tensor [1, 12].
            output_path: Path to save pose file.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        np.savetxt(output_path, pose[0].cpu().numpy())

    def save_render(
        self,
        image: torch.Tensor,
        output_path: str | Path,
        mask: torch.Tensor | None = None,
    ):
        """Save rendered image.

        Args:
            image: Rendered image [B, C, H, W] or [B, 4, H, W] with alpha.
            output_path: Path to save image.
            mask: Optional mask to apply.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        img = image[0].clamp(0, 1)

        if mask is not None:
            mask = mask[0].clamp(0, 1)
            if img.shape[0] == 3:
                img = torch.cat([img, mask[0:1]], dim=0)

        img = img.detach().permute(1, 2, 0).cpu().numpy()
        img = (img * 255).astype(np.uint8)

        Image.fromarray(img).save(output_path)
