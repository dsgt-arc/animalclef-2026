"""Local matching — LightGlue branches, Kornia SIFT, LocalFeatureStore.

Heavy torch / lightglue / kornia imports happen inside ``__init__`` so the
module can be imported on CPU-only test machines without those packages
installed. The Luigi ``RunLocalMatching`` task is a Phase B stub.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np


from .base import BaseTask


LIGHTGLUE_MATCHER_CONF = dict(
    n_layers=7,
    filter_threshold=0.10,
    depth_confidence=0.90,
    width_confidence=-1,
    flash=True,
    mp=True,
)


def pil_to_tensor_rgb(img):
    import torch
    from PIL import Image  # noqa: F401

    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def load_rgb_tensor(path: str, max_side: Optional[int] = None):
    import torch
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(path) as img_in:
            img = img_in.convert("RGB")
    except (OSError, ValueError, UnidentifiedImageError) as exc:
        side = max(16, int(max_side)) if max_side is not None else 16
        print(f"[WARN] Failed to decode image {path}: {exc}. Using blank fallback.")
        return torch.zeros((3, side, side), dtype=torch.float32)
    if max_side is not None and max(img.size) > max_side:
        scale = max_side / max(img.size)
        new_size = (
            max(16, int(img.size[0] * scale)),
            max(16, int(img.size[1] * scale)),
        )
        img = img.resize(new_size, Image.BILINEAR)
    return pil_to_tensor_rgb(img)


def squeeze_batch_dict(d: Dict[str, Any]) -> Dict[str, Any]:
    import torch

    out = {}
    for k, v in d.items():
        if torch.is_tensor(v) and v.ndim > 0 and v.shape[0] == 1:
            out[k] = v[0]
        else:
            out[k] = v
    return out


def to_device_dict(d: Dict[str, Any], device) -> Dict[str, Any]:
    import torch

    out = {}
    for k, v in d.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


def detach_cpu_dict(d: Dict[str, Any]) -> Dict[str, Any]:
    import torch

    out = {}
    for k, v in d.items():
        if torch.is_tensor(v):
            out[k] = v.detach().cpu()
        else:
            out[k] = v
    return out


def make_empty_local_feats(image) -> Dict[str, Any]:
    import torch

    return {
        "keypoints": torch.empty((0, 2), dtype=torch.float32),
        "descriptors": torch.empty((0, 0), dtype=torch.float32),
        "keypoint_scores": torch.empty((0,), dtype=torch.float32),
        "scales": torch.empty((0,), dtype=torch.float32),
        "oris": torch.empty((0,), dtype=torch.float32),
        "hw": tuple(image.shape[-2:]),
    }


class OfficialLightGlueBranch:
    """LightGlue matcher + extractor for one keypoint family."""

    def __init__(self, kind: str, max_num_keypoints: int, device):
        from lightglue import LightGlue
        from lightglue import SuperPoint as LGSuperPoint
        from lightglue import DISK as LGDISK
        from lightglue import ALIKED as LGALIKED
        from lightglue import SIFT as LGSIFT

        self.kind = kind
        self.device = device

        if kind == "superpoint":
            self.extractor = (
                LGSuperPoint(max_num_keypoints=max_num_keypoints).eval().to(device)
            )
        elif kind == "disk":
            self.extractor = (
                LGDISK(max_num_keypoints=max_num_keypoints).eval().to(device)
            )
        elif kind == "aliked":
            self.extractor = (
                LGALIKED(max_num_keypoints=max_num_keypoints).eval().to(device)
            )
        elif kind == "sift":
            self.extractor = (
                LGSIFT(
                    max_num_keypoints=max_num_keypoints,
                    backend="opencv",
                    nms_radius=None,
                )
                .eval()
                .to(device)
            )
        else:
            raise ValueError(kind)

        self.matcher = (
            LightGlue(features=kind, **LIGHTGLUE_MATCHER_CONF).eval().to(device)
        )


class KorniaSIFTBranch:
    """Kornia SIFT extractor + AdaLAM / FGINN matcher."""

    def __init__(self, num_features: int, device):
        import kornia.feature as KF

        self.device = device
        self.extractor = (
            KF.SIFTFeature(
                num_features=num_features,
                upright=False,
                rootsift=True,
                device=device,
            )
            .eval()
            .to(device)
        )


class LocalFeatureStore:
    """Per-path image + feature cache across all active local-match branches."""

    def __init__(
        self,
        root_dir: str,
        max_side: int,
        max_kp: int,
        active_branches: Iterable[str],
        device,
    ):
        self.root_dir = root_dir
        self.max_side = max_side
        self.device = device
        self.active_branches = tuple(active_branches)
        self.image_cache: Dict[str, Any] = {}
        self.feature_cache: Dict[Tuple[str, str], Dict[str, Any]] = {}

        self.lg_branches: Dict[str, OfficialLightGlueBranch] = {}
        if "lg_superpoint" in self.active_branches:
            self.lg_branches["lg_superpoint"] = OfficialLightGlueBranch(
                "superpoint", max_kp, device
            )
        if "lg_disk" in self.active_branches:
            self.lg_branches["lg_disk"] = OfficialLightGlueBranch(
                "disk", max_kp, device
            )
        if "lg_aliked" in self.active_branches:
            self.lg_branches["lg_aliked"] = OfficialLightGlueBranch(
                "aliked", max_kp, device
            )
        if "lg_sift" in self.active_branches:
            self.lg_branches["lg_sift"] = OfficialLightGlueBranch(
                "sift", max_kp, device
            )

        self.k_sift = None
        if any(b in self.active_branches for b in ("k_sift_adalam", "k_sift_fginn")):
            self.k_sift = KorniaSIFTBranch(max_kp, device)

    def get_image(self, rel_path: str):
        if rel_path not in self.image_cache:
            abs_path = os.path.join(self.root_dir, rel_path)
            self.image_cache[rel_path] = load_rgb_tensor(
                abs_path, max_side=self.max_side
            )
        return self.image_cache[rel_path]

    def summarize_pair(
        self, path0: str, path1: str
    ) -> Dict[str, float]:  # pragma: no cover
        raise NotImplementedError(
            "LocalFeatureStore.summarize_pair will be wired in Phase B. "
            "See openspec/changes/promote-pipeline-package/tasks.md section 5."
        )


class RunLocalMatching(BaseTask):
    """Run local matching for the shortlist of retrieval candidates.

    Phase B: loads ``TopKRetrieval`` output, builds a ``LocalFeatureStore``
    with the species' ``active_local_branches``, and emits
    ``matching/local_scores.parquet``.
    """

    resources = {"gpu": 1}

    def requires(self):
        from .retrieval import TopKRetrieval

        return TopKRetrieval(
            species=self.species,
            data_root=self.data_root,
            artifact_root=self.artifact_root,
            config_path=self.config_path,
            backbone="miewid",  # resolved per-species in Phase B
            retrieval_k_test=40,
        )

    def output(self):
        return self.output_path("matching", "local_scores.parquet")

    def run(self):  # pragma: no cover - Phase B
        raise NotImplementedError(
            "RunLocalMatching.run() will be implemented in Phase B. "
            "See openspec/changes/promote-pipeline-package/tasks.md section 5."
        )
