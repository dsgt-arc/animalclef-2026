"""Fauna3D inference wrapper.

Lifted from ``users/anthony/experiments/003-gaussian-texture-fusion/src/gaussian_fusion/fauna.py``.
Retains the consensus-mesh helpers (``encode_shape_embedding`` /
``build_canonical`` / ``infer_with_canonical``) because canonical-UV matching
needs every image to share one UV chart layout. Without consensus, DMTet
produces per-image topology drift and UV pixel positions stop being
comparable across images — DISK keypoint matching breaks.
"""

from __future__ import annotations

import os
import subprocess
import sys
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch


@contextmanager
def _working_directory(path: Path):
    old_cwd = os.getcwd()
    try:
        os.chdir(path)
        yield
    finally:
        os.chdir(old_cwd)


def _git_repo_root() -> Path | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--show-toplevel"],
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return Path(out.decode().strip())


def resolve_fauna_root() -> Path:
    """Locate ``vendor/3DAnimals``.

    Resolution order:

    1. ``FAUNA_ROOT`` environment variable.
    2. ``<git repo root>/vendor/3DAnimals``.
    3. Walk parents from this file (last-resort fallback).
    """
    env = os.environ.get("FAUNA_ROOT")
    if env:
        path = Path(env)
        if path.is_dir():
            return path
        raise FileNotFoundError(f"FAUNA_ROOT={env} is not a directory")

    repo = _git_repo_root()
    if repo is not None:
        candidate = repo / "vendor" / "3DAnimals"
        if candidate.is_dir():
            return candidate

    for parent in Path(__file__).resolve().parents:
        candidate = parent / "vendor" / "3DAnimals"
        if candidate.is_dir():
            return candidate

    raise FileNotFoundError(
        "Could not locate vendor/3DAnimals. Set FAUNA_ROOT or run from a "
        "checkout containing vendor/3DAnimals."
    )


def default_checkpoint_path(fauna_root: Path | None = None) -> Path:
    fauna_root = fauna_root or resolve_fauna_root()
    return (
        fauna_root / "results" / "fauna" / "pretrained_fauna" / "pretrained_fauna.pth"
    )


class FaunaInference:
    """Lazy-loading wrapper around Fauna3D's pretrained model."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        config_name: str = "test_fauna",
        device: str | None = None,
        fauna_root: str | Path | None = None,
    ):
        self._fauna_root = Path(fauna_root) if fauna_root else resolve_fauna_root()
        self.checkpoint_path = (
            Path(checkpoint_path)
            if checkpoint_path
            else default_checkpoint_path(self._fauna_root)
        )
        self.config_name = config_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self._model = None
        self._ctx = None
        self._cfg = None
        self._epoch = 0
        self._total_iter = 0
        self._canonical_prior = None

    @property
    def fauna_root(self) -> Path:
        return self._fauna_root

    def _ensure_sys_path(self) -> None:
        s = str(self._fauna_root)
        if s not in sys.path:
            sys.path.insert(0, s)

    def _load_config(self):
        from hydra import compose, initialize_config_dir
        from hydra.core.global_hydra import GlobalHydra

        config_dir = self._fauna_root / "config"
        GlobalHydra.instance().clear()
        with initialize_config_dir(config_dir=str(config_dir), version_base=None):
            return compose(config_name=self.config_name)

    @property
    def model(self):
        if self._model is None:
            self._ensure_sys_path()

            from model import build_model
            from model.utils.misc import setup_runtime

            cfg = self._load_config()
            self.device = setup_runtime(cfg)

            with _working_directory(self._fauna_root):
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
        if self._ctx is None:
            import nvdiffrast.torch as dr

            self._ctx = dr.RasterizeCudaContext()
        return self._ctx

    @property
    def in_image_size(self) -> int:
        if self._cfg is None:
            _ = self.model  # force load
        return int(self._cfg.dataset.in_image_size)

    def preprocess_image(self, pil_image) -> torch.Tensor:
        """Resize a PIL image to Fauna's expected input shape ``[1, 1, 3, S, S]``."""
        import torchvision.transforms.functional as TF

        size = self.in_image_size
        tensor = TF.to_tensor(pil_image.convert("RGB"))
        tensor = torch.nn.functional.interpolate(
            tensor.unsqueeze(0),
            size=(size, size),
            mode="bilinear",
            align_corners=False,
        )
        return tensor.unsqueeze(1).to(self.device)

    @torch.no_grad()
    def infer(self, image: torch.Tensor) -> dict[str, Any]:
        """Run Fauna inference on a preprocessed image batch."""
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
            "class_vector": bank_embedding[0],
            "dino_pred": dino_pred,
        }

    @torch.no_grad()
    def encode_shape_embedding(self, image: torch.Tensor) -> torch.Tensor:
        """Encode an image to its 128-d shape embedding (no DMTet)."""
        model = self.model
        images = image.reshape(-1, *image.shape[2:])  # [B*T, C, H, W]
        images_in = images * 2 - 1
        global_feat = model.netBase.forward_frozen_ViT(
            images_in, model.netInstance.netEncoder
        )
        _, embeddings, _ = model.netBase.retrieve_memory_bank(global_feat, [image])
        return embeddings  # (B, 128)

    @torch.no_grad()
    def build_canonical(self, embedding: torch.Tensor):
        """Run DMTet once with a (typically averaged) embedding and cache the result."""
        model = self.model
        self._canonical_prior = model.netBase.netShape.getMesh(
            total_iter=self._total_iter,
            jitter_grid=False,
            feats=embedding,
        )
        return self._canonical_prior

    def set_canonical(self, prior_shape) -> None:
        """Inject a pre-built canonical mesh (from disk)."""
        self._canonical_prior = prior_shape

    @property
    def canonical_prior(self):
        if self._canonical_prior is None:
            raise RuntimeError(
                "No canonical mesh cached; call build_canonical() or set_canonical()"
            )
        return self._canonical_prior

    @torch.no_grad()
    def infer_with_canonical(self, image: torch.Tensor) -> dict[str, Any]:
        """Run instance prediction against the cached canonical mesh.

        Skips DMTet entirely; the returned ``shape`` shares the canonical mesh's
        face topology, with per-image LBS deformation applied.
        """
        if self._canonical_prior is None:
            raise RuntimeError(
                "No canonical mesh cached. Call build_canonical() or set_canonical()."
            )
        model = self.model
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
        }


# ---------------------------------------------------------------------------
# Consensus mesh serialization
# ---------------------------------------------------------------------------


def save_consensus_mesh(
    path: str | Path,
    prior_shape,
    embedding: torch.Tensor,
    image_ids: list[str],
) -> None:
    """Pickle the canonical mesh + the embedding it was built from.

    Atomic: writes to a temp sibling and renames on success. Without this,
    a SIGTERM mid-write would leave a corrupt ``canonical_mesh.pt`` and
    Luigi would treat the task as complete on the next attempt — every
    subsequent UV inference would then fail with an opaque pickle error.
    """
    payload = {
        "prior_shape": prior_shape,
        "embedding": embedding.detach().cpu(),
        "image_ids": list(image_ids),
        "n_images": int(len(image_ids)),
    }
    final_path = Path(path)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = final_path.with_name(f".{final_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, final_path)
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def load_consensus_mesh(
    path: str | Path, device: str | torch.device | None = None
) -> dict:
    """Load a previously saved consensus mesh.

    Requires Fauna's ``model.geometry.dlmesh.DLMesh`` (or whichever Mesh class
    was originally pickled) to be importable. The caller must have already
    invoked :meth:`FaunaInference._ensure_sys_path` or otherwise put
    ``vendor/3DAnimals`` on ``sys.path``.
    """
    payload = torch.load(path, map_location=device or "cpu", weights_only=False)
    return payload
