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
        self.checkpoint_path = Path(checkpoint_path)
        self.config_path = config_path
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self._model = None
        self._ctx = None
        self._canonical_prior = None

    def _setup_fauna_path(self):
        """Add Fauna to Python path."""
        # Path: fauna.py -> gaussian_fusion -> src -> 003-gaussian-texture-fusion
        #       -> experiments -> anthony -> users -> animalclef-2026
        fauna_root = Path(__file__).parents[6] / "vendor" / "3DAnimals"
        if str(fauna_root) not in sys.path:
            sys.path.insert(0, str(fauna_root))

    def _load_config(self, config_path: Path | None = None):
        """Load Fauna config using Hydra compose API."""
        from hydra import compose, initialize_config_dir
        from hydra.core.global_hydra import GlobalHydra

        fauna_root = Path(__file__).parents[6] / "vendor" / "3DAnimals"
        config_dir = fauna_root / "config"

        if config_path:
            config_name = Path(config_path).stem
        else:
            config_name = "test_fauna"

        GlobalHydra.instance().clear()

        with initialize_config_dir(config_dir=str(config_dir), version_base=None):
            cfg = compose(config_name=config_name)

        return cfg

    @property
    def fauna_root(self) -> Path:
        """Get the Fauna root directory."""
        return Path(__file__).parents[6] / "vendor" / "3DAnimals"

    @property
    def model(self):
        """Lazy-load the Fauna model."""
        if self._model is None:
            self._setup_fauna_path()

            from model import build_model
            from model.utils.misc import setup_runtime

            cfg = self._load_config(self.config_path)
            self.device = setup_runtime(cfg)

            with working_directory(self.fauna_root):
                self._model = build_model(cfg.model)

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

        Returns:
            Preprocessed image tensor [1, 1, 3, H, W].
        """
        image = Image.open(rgb_path).convert("RGB")
        tensor = T.ToTensor()(image)  # [3, H, W]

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
    def encode_shape_embedding(self, image: torch.Tensor) -> torch.Tensor:
        """Encode a single image to its shape embedding vector.

        Runs the frozen ViT encoder + memory bank lookup. Does NOT run DMTet
        or any mesh generation. Cheap (~20ms per image).

        Args:
            image: Preprocessed image [B, T, C, H, W] from load_image().

        Returns:
            Per-image shape embedding, shape (B, 128).
        """
        model = self.model
        images = image.reshape(-1, *image.shape[2:])  # [B*T, C, H, W]
        images_in = images * 2 - 1  # scale to [-1, 1] for ViT

        global_feat = model.netBase.forward_frozen_ViT(
            images_in, model.netInstance.netEncoder
        )
        # retrieve_memory_bank: cosine lookup into learned bank (60 × 128),
        # returns weighted sum of bank slots per image.
        # The `batch` parameter is unused — only batch_features matter.
        _, embeddings, _ = model.netBase.retrieve_memory_bank(global_feat, [image])
        return embeddings  # (B, 128)

    @torch.no_grad()
    def build_canonical(self, embedding: torch.Tensor):
        """Generate canonical mesh from a shape embedding and cache it.

        Runs DMTet once with the given embedding (typically the mean of
        per-image embeddings from encode_shape_embedding).

        Args:
            embedding: Shape embedding vector, shape (128,).

        Returns:
            The canonical prior_shape mesh.
        """
        model = self.model
        self._canonical_prior = model.netBase.netShape.getMesh(
            total_iter=self._total_iter,
            jitter_grid=False,
            feats=embedding,
        )
        return self._canonical_prior

    @torch.no_grad()
    def infer(self, image: torch.Tensor) -> dict[str, Any]:
        """Run full Fauna inference on an image.

        Returns:
            Dictionary containing shape, prior_shape, pose, mvp, w2c, campos,
            texture_pred, im_features, deform, all_arti_params, light, etc.
        """
        model = self.model

        prior_shape, dino_pred, bank_embedding = model.netBase(
            total_iter=self._total_iter,
            is_training=False,
            batch=[image],
            bank_enc=model.netInstance.netEncoder,
        )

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

    @torch.no_grad()
    def infer_with_canonical(self, image: torch.Tensor) -> dict[str, Any]:
        """Run inference using the cached canonical mesh topology.

        Must call build_canonical() first to establish the prior_shape.
        Skips netBase (DMTet) entirely — only runs the instance predictor
        (encoder → pose → articulation/skinning) with the cached canonical
        mesh. The returned shape has identical face topology to the cached
        prior, with per-image LBS deformation applied.

        Returns:
            Dictionary with shape, prior_shape, mvp, w2c, campos, etc.
        """
        if self._canonical_prior is None:
            raise RuntimeError(
                "No canonical mesh cached. Call build_canonical() first."
            )

        model = self.model

        # Run only netInstance with the cached canonical mesh.
        # netBase is skipped — we don't need a fresh DMTet mesh.
        # The instance predictor runs: encoder → pose → articulation(skinning).
        # Skinning moves vertices but preserves face connectivity, so the
        # returned shape has the exact same topology as _canonical_prior.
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
            image,
            self._canonical_prior,
            self._epoch,
            self._total_iter,
            is_training=False,
        )

        return {
            "shape": shape,
            "prior_shape": self._canonical_prior,
            "mvp": mvp,
            "w2c": w2c,
            "campos": campos,
            "all_arti_params": all_arti_params,
        }

    def save_mesh_obj(
        self,
        shape,
        output_path: str | Path,
        compress: bool = True,
    ):
        """Save mesh to OBJ file (optionally gzip compressed)."""
        import gzip

        output_path = Path(output_path)
        if compress and not output_path.suffix == ".gz":
            output_path = output_path.with_suffix(output_path.suffix + ".gz")
        output_path.parent.mkdir(parents=True, exist_ok=True)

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

        open_fn = gzip.open if compress else open
        mode = "wt" if compress else "w"
        with open_fn(output_path, mode) as f:
            for v in v_pos:
                f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")

            if v_tex is not None:
                for vt in v_tex:
                    f.write(f"vt {vt[0]:.6f} {vt[1]:.6f}\n")

            if v_tex is not None and t_tex_idx is not None:
                for fp, ft in zip(t_pos_idx, t_tex_idx):
                    f.write(
                        f"f {fp[0] + 1}/{ft[0] + 1} {fp[1] + 1}/{ft[1] + 1} {fp[2] + 1}/{ft[2] + 1}\n"
                    )
            else:
                for fp in t_pos_idx:
                    f.write(f"f {fp[0] + 1} {fp[1] + 1} {fp[2] + 1}\n")

    def save_render(
        self,
        image: torch.Tensor,
        output_path: str | Path,
        mask: torch.Tensor | None = None,
    ):
        """Save rendered image."""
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
