"""AnimalCLEF 2026 local pipeline.

Converted from a Colab notebook into a normal Python script with local
environment management via `uv`.
"""

# AnimalCLEF 2026 fast local-matcher + graph-clustering baseline
# -----------------------------------------------------------------------------
# This version is tuned for a single fast CUDA GPU (for example A100) and makes
# the following practical speed-oriented changes compared to the original script:
# 1) GPU top-k retrieval with torch instead of CPU numpy matmul/argpartition.
# 2) One global model instance per model_type (reuse across species).
# 3) Cache train global features from pair-model training and reuse at inference.
# 4) Per-backbone normalization (fixes MegaDescriptor preprocessing mismatch).
# 5) torch.inference_mode + pinned-memory + non_blocking copies + TF32 +
#    channels_last for global feature extraction.
# 6) Faster local stage by default: fewer active branches + fewer keypoints +
#    a narrower pair shortlist than the retrieval graph breadth.
# 7) Cache each decoded local image once per path, not once per branch.
# 8) Fix LightGBM row bagging by setting subsample_freq.
# 9) Remove dead/unused helpers and generalize local-support checks.

import argparse
import gc
import os
import random
import warnings
from itertools import product
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageFile, UnidentifiedImageError
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torchvision.transforms as T
from torch.utils.data import DataLoader

import timm
from transformers import AutoModel
from sklearn.metrics import adjusted_rand_score
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupShuffleSplit, train_test_split
import lightgbm as lgb
from transformers.modeling_utils import PreTrainedModel

import igraph as ig
import kornia as K
import kornia.feature as KF
import leidenalg as la

from lightglue import LightGlue
from lightglue import SuperPoint as LGSuperPoint
from lightglue import DISK as LGDISK
from lightglue import ALIKED as LGALIKED
from lightglue import SIFT as LGSIFT

from wildlife_datasets.datasets import AnimalCLEF2026

warnings.filterwarnings("ignore")
ImageFile.LOAD_TRUNCATED_IMAGES = True

# -----------------------------------------------------------------------------
# Runtime config
# -----------------------------------------------------------------------------

DEFAULT_ROOT_DIR = os.environ.get("ANIMALCLEF_ROOT", os.path.join(os.getcwd(), "data"))
DEFAULT_OUTPUT_CSV = os.environ.get("ANIMALCLEF_OUTPUT", "submission.csv")
ROOT_DIR = DEFAULT_ROOT_DIR
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IS_CUDA = DEVICE.type == "cuda"
SEED = 42

# A100-friendly defaults.
GLOBAL_BATCH_SIZE = 96 if IS_CUDA else 32
NUM_WORKERS = min(8, os.cpu_count() or 4)
PIN_MEMORY = IS_CUDA
PERSISTENT_WORKERS = NUM_WORKERS > 0
PREFETCH_FACTOR = 4 if NUM_WORKERS > 0 else None

# Global-model inference settings.
USE_CHANNELS_LAST = IS_CUDA
GLOBAL_AMP_ENABLED = IS_CUDA
GLOBAL_AMP_DTYPE = (
    torch.bfloat16
    if IS_CUDA and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported()
    else torch.float16
)
COMPILE_GLOBAL_MODELS = False  # optional: turn on only after benchmarking
COMPILE_GLOBAL_MODE = "default"

# GPU retrieval settings.
RETRIEVAL_CHUNK_SIZE = 4096
STORE_GLOBAL_FEATURES_FP16 = True

# Local matching speed/quality tradeoff.
ACTIVE_LOCAL_BRANCHES = (
    "lg_superpoint",
    "lg_sift",
    "lg_aliked",
    "lg_disk",
)
LIGHTGLUE_MATCHER_CONF = dict(
    n_layers=7,
    filter_threshold=0.10,
    depth_confidence=0.90,
    width_confidence=-1,   # disable adaptive width pruning; prevents empty-pruning crash
    flash=True,
    mp=IS_CUDA,
)
COMPILE_LIGHTGLUE = IS_CUDA
LIGHTGLUE_COMPILE_MODE = "reduce-overhead"

# Optional benchmark knob for your hardware. Leave as None unless you have
# benchmarked LightGlue on your A100 and want to override the default.
LIGHTGLUE_PRUNING_KEYPOINT_THRESHOLD_CUDA: Optional[int] = None

# Global preprocess per backbone.
MODEL_PREPROCESS = {
    "miewid": {
        "mean": (0.485, 0.456, 0.406),
        "std": (0.229, 0.224, 0.225),
    },
    "megadescriptor": {
        "mean": (0.5, 0.5, 0.5),
        "std": (0.5, 0.5, 0.5),
    },
}

# Species config.
# retrieval_k_* controls the graph neighborhood used for mutual/common-neighbor
# context. pair_k_* controls how many of those candidates actually get the
# expensive local matching stage.
SPECIES_CONFIG = {
    "LynxID2025": {
        "model_type": "miewid",
        "image_size": 512,
        "retrieval_k_test": 40,
        "pair_k_test": 20,
        "retrieval_k_train": 30,
        "pair_k_train": 20,
        "train_pair_topk": 48,
        "tau_core": 0.93,
        "tau_expand": 0.88,
        "leiden_resolution": 0.02,
        "leiden_edge_floor": 0.82,
        "min_common_nbrs": 2,
        "known_attach_p": 0.94,
        "known_attach_margin": 0.04,
        "known_attach_support": 2,
        "local_max_side": 512,
        "local_max_kp": 2048,
        "max_pos_per_img": 6,
        "max_neg_per_img": 6,
        "min_lg_strong_matches": 3,
        "min_k_matches": 8,
    },
    "SalamanderID2025": {
        "model_type": "miewid",
        "image_size": 512,
        "retrieval_k_test": 60,
        "pair_k_test": 30,
        "retrieval_k_train": 30,
        "pair_k_train": 30,
        "train_pair_topk": 72,
        "tau_core": 0.96,
        "tau_expand": 0.88,
        "leiden_resolution": 0.03,
        "leiden_edge_floor": 0.90,
        "min_common_nbrs": 3,
        "known_attach_p": 0.95,
        "known_attach_margin": 0.04,
        "known_attach_support": 2,
        "local_max_side": 512,
        "local_max_kp": 2048,
        "max_pos_per_img": 8,
        "max_neg_per_img": 8,
        "min_lg_strong_matches": 3,
        "min_k_matches": 8,
    },
    "SeaTurtleID2022": {
        "model_type": "megadescriptor",
        "image_size": 384,
        "retrieval_k_test": 50,
        "pair_k_test": 25,
        "retrieval_k_train": 30,
        "pair_k_train": 30,
        "train_pair_topk": 48,
        "tau_core": 0.92,
        "tau_expand": 0.85,
        "leiden_resolution": 0.02,
        "leiden_edge_floor": 0.81,
        "min_common_nbrs": 2,
        "known_attach_p": 0.93,
        "known_attach_margin": 0.04,
        "known_attach_support": 2,
        "local_max_side": 512,
        "local_max_kp": 2048,
        "max_pos_per_img": 6,
        "max_neg_per_img": 6,
        "min_lg_strong_matches": 3,
        "min_k_matches": 8,
    },
    "TexasHornedLizards": {
        "model_type": "miewid",
        "image_size": 512,
        "retrieval_k_test": 60,
        "pair_k_test": 30,
        "retrieval_k_train": 0,
        "pair_k_train": 0,
        "train_pair_topk": 0,
        "tau_core": 0.95,
        "tau_expand": 0.90,
        "min_common_nbrs": 3,
        "known_attach_p": 1.0,  # disabled in practice when no train IDs exist
        "known_attach_margin": 1.0,
        "known_attach_support": 99,
        "local_max_side": 512,
        "local_max_kp": 2048,
        "max_pos_per_img": 0,
        "max_neg_per_img": 0,
        "min_lg_strong_matches": 3,
        "min_k_matches": 8,
    },
}

PAIR_MODEL_PARAMS = dict(
    objective="binary",
    n_estimators=250,
    learning_rate=0.06,
    num_leaves=63,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=0.5,
    is_unbalance=True,
    n_jobs=-1,
    random_state=SEED,
)

# Pseudo-validation / per-species tuning.
PSEUDOVAL_ENABLED = False
PSEUDOVAL_NOVEL_ID_FRAC = 0.30
PSEUDOVAL_KNOWN_TEST_FRAC = 0.50
PSEUDOVAL_MIN_IDENTITIES = 6
PSEUDOVAL_RANDOM_STATE = SEED + 1000

for _species, _cfg in SPECIES_CONFIG.items():
    _cfg.setdefault("cluster_method", "leiden")
    _cfg.setdefault("leiden_resolution", 0.03)
    _cfg.setdefault("leiden_edge_floor", _cfg["tau_expand"])
    _cfg.setdefault("leiden_n_iterations", -1)
    _cfg.setdefault("leiden_max_comm_size", 0)
    _cfg.setdefault(
        "tune_grid",
        {
            "tau_core": sorted(
                {
                    round(max(0.0, min(0.999, _cfg["tau_core"] + d)), 4)
                    for d in (-0.01, 0.0, 0.01)
                }
            ),
            "tau_expand": sorted(
                {
                    round(max(0.0, min(0.999, _cfg["tau_expand"] + d)), 4)
                    for d in (-0.02, 0.0, 0.02)
                }
            ),
            "leiden_resolution": [0.02, 0.03, 0.05, 0.08],
            "leiden_edge_floor": sorted(
                {
                    round(max(0.0, min(0.999, _cfg["tau_expand"] + d)), 4)
                    for d in (-0.04, 0.0, 0.02)
                }
            ),
        },
    )

if IS_CUDA:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if IS_CUDA:
        torch.cuda.manual_seed_all(seed)


seed_everything(SEED)

# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------


def maybe_empty_cuda_cache() -> None:
    gc.collect()
    if IS_CUDA:
        torch.cuda.empty_cache()


def make_loader(dataset, batch_size: int) -> DataLoader:
    kwargs = dict(
        dataset=dataset,
        batch_size=batch_size,
        num_workers=NUM_WORKERS,
        shuffle=False,
        pin_memory=PIN_MEMORY,
    )
    if NUM_WORKERS > 0:
        kwargs["persistent_workers"] = PERSISTENT_WORKERS
        kwargs["prefetch_factor"] = PREFETCH_FACTOR
    return DataLoader(**kwargs)


class SquarePad:
    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        m = max(w, h)
        pad_l = (m - w) // 2
        pad_t = (m - h) // 2
        pad_r = m - w - pad_l
        pad_b = m - h - pad_t
        return T.functional.pad(img, [pad_l, pad_t, pad_r, pad_b], fill=0)


# -----------------------------------------------------------------------------
# Global models
# -----------------------------------------------------------------------------


def patch_transformers_remote_model_compat() -> None:
    if not hasattr(PreTrainedModel, "all_tied_weights_keys"):
        @property
        def all_tied_weights_keys(self):
            keys = getattr(self, "_tied_weights_keys", None) or []
            return {k: k for k in keys}

        PreTrainedModel.all_tied_weights_keys = all_tied_weights_keys


class MiewIDWrapper(nn.Module):
    def __init__(self):
        super().__init__()
        patch_transformers_remote_model_compat()
        self.backbone = AutoModel.from_pretrained(
            "conservationxlabs/miewid-msv3",
            trust_remote_code=True,
            revision="main",        # replace with a pinned commit hash once you choose one
            code_revision="main",   # replace with the same pinned commit hash if desired
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class MegaDescriptorWrapper(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model(
            "hf-hub:BVRA/MegaDescriptor-L-384",
            pretrained=True,
        )
        self.backbone.reset_classifier(0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


_MODEL_CACHE: Dict[str, nn.Module] = {}


def get_model(model_type: str) -> nn.Module:
    if model_type in _MODEL_CACHE:
        return _MODEL_CACHE[model_type]

    if model_type == "miewid":
        model = MiewIDWrapper()
    elif model_type == "megadescriptor":
        model = MegaDescriptorWrapper()
    else:
        raise ValueError(f"Unknown model_type={model_type}")

    model = model.to(DEVICE)
    if USE_CHANNELS_LAST:
        try:
            model = model.to(memory_format=torch.channels_last)
        except Exception:
            pass
    model.eval()

    if COMPILE_GLOBAL_MODELS and hasattr(torch, "compile"):
        try:
            model = torch.compile(model, mode=COMPILE_GLOBAL_MODE)
        except Exception:
            pass

    _MODEL_CACHE[model_type] = model
    return model


def get_global_transform(model_type: str, image_size: int) -> T.Compose:
    prep = MODEL_PREPROCESS[model_type]
    return T.Compose(
        [
            SquarePad(),
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(mean=prep["mean"], std=prep["std"]),
        ]
    )


@torch.inference_mode()
def extract_global_features(
    model: nn.Module,
    dataset,
    model_type: str,
    image_size: int,
) -> torch.Tensor:
    dataset.transform = get_global_transform(model_type, image_size)
    loader = make_loader(dataset, batch_size=GLOBAL_BATCH_SIZE)
    all_features: List[torch.Tensor] = []

    for batch in tqdm(loader, leave=False):
        images = batch[0]
        images = images.to(DEVICE, non_blocking=PIN_MEMORY)
        if USE_CHANNELS_LAST and images.ndim == 4:
            images = images.contiguous(memory_format=torch.channels_last)

        if GLOBAL_AMP_ENABLED:
            with torch.autocast(device_type="cuda", dtype=GLOBAL_AMP_DTYPE):
                feats = model(images) + model(torch.flip(images, dims=[3]))
        else:
            feats = model(images) + model(torch.flip(images, dims=[3]))

        feats = torch.nn.functional.normalize(feats.float(), p=2, dim=1)
        feats = feats.cpu()
        if STORE_GLOBAL_FEATURES_FP16:
            feats = feats.half()
        all_features.append(feats)

    if not all_features:
        return torch.empty((0, 0), dtype=torch.float16 if STORE_GLOBAL_FEATURES_FP16 else torch.float32)
    return torch.cat(all_features, dim=0)


# -----------------------------------------------------------------------------
# Local features
# -----------------------------------------------------------------------------


def pil_to_tensor_rgb(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def load_rgb_tensor(path: str, max_side: Optional[int] = None) -> torch.Tensor:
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
    out = {}
    for k, v in d.items():
        if torch.is_tensor(v) and v.ndim > 0 and v.shape[0] == 1:
            out[k] = v[0]
        else:
            out[k] = v
    return out


def to_device_dict(d: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out = {}
    for k, v in d.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


def detach_cpu_dict(d: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for k, v in d.items():
        if torch.is_tensor(v):
            out[k] = v.detach().cpu()
        else:
            out[k] = v
    return out

def make_empty_local_feats(image: torch.Tensor) -> Dict[str, Any]:
    return {
        "keypoints": torch.empty((0, 2), dtype=torch.float32),
        "descriptors": torch.empty((0, 0), dtype=torch.float32),
        "keypoint_scores": torch.empty((0,), dtype=torch.float32),
        "scales": torch.empty((0,), dtype=torch.float32),
        "oris": torch.empty((0,), dtype=torch.float32),
        "hw": tuple(image.shape[-2:]),
    }


class OfficialLightGlueBranch:
    def __init__(self, kind: str, max_num_keypoints: int, device: torch.device):
        self.kind = kind
        self.device = device

        if kind == "superpoint":
            self.extractor = LGSuperPoint(max_num_keypoints=max_num_keypoints).eval().to(device)
        elif kind == "disk":
            self.extractor = LGDISK(max_num_keypoints=max_num_keypoints).eval().to(device)
        elif kind == "aliked":
            self.extractor = LGALIKED(max_num_keypoints=max_num_keypoints).eval().to(device)
        elif kind == "sift":
            self.extractor = LGSIFT(
                max_num_keypoints=max_num_keypoints,
                backend="opencv",
                nms_radius=None,   # disables filter_dog_point, where your crash occurs
            ).eval().to(device)
        else:
            raise ValueError(kind)

        if LIGHTGLUE_PRUNING_KEYPOINT_THRESHOLD_CUDA is not None:
            try:
                LightGlue.pruning_keypoint_thresholds["cuda"] = int(LIGHTGLUE_PRUNING_KEYPOINT_THRESHOLD_CUDA)
            except Exception:
                pass

        self.matcher = LightGlue(features=kind, **LIGHTGLUE_MATCHER_CONF).eval().to(device)

        if COMPILE_LIGHTGLUE and device.type == "cuda" and hasattr(self.matcher, "compile"):
            try:
                self.matcher.compile(mode=LIGHTGLUE_COMPILE_MODE)
            except Exception:
                pass

    @torch.inference_mode()
    def extract(self, image: torch.Tensor) -> Dict[str, Any]:
        try:
            feats = self.extractor.extract(
                image.to(self.device, non_blocking=True),
                resize=None,
            )
            feats = detach_cpu_dict(feats)
            feats["hw"] = tuple(image.shape[-2:])
            return feats
        except (ValueError, RuntimeError, IndexError, TypeError):
            return make_empty_local_feats(image)

    @torch.inference_mode()
    def match_summary(self, feats0: Dict[str, Any], feats1: Dict[str, Any], prefix: str) -> Dict[str, float]:
        f0 = squeeze_batch_dict(feats0)
        f1 = squeeze_batch_dict(feats1)

        nk0 = int(f0["keypoints"].shape[-2]) if "keypoints" in f0 else 0
        nk1 = int(f1["keypoints"].shape[-2]) if "keypoints" in f1 else 0

        # If either side has no keypoints, return a clean zero-feature row
        # instead of calling LightGlue.
        if nk0 == 0 or nk1 == 0:
            return {
                f"{prefix}_n": 0,
                f"{prefix}_ratio": 0.0,
                f"{prefix}_mean": 0.0,
                f"{prefix}_sum": 0.0,
                f"{prefix}_s05": 0,
                f"{prefix}_s08": 0,
            }

        def _zero_summary() -> Dict[str, float]:
            return {
                f"{prefix}_n": 0,
                f"{prefix}_ratio": 0.0,
                f"{prefix}_mean": 0.0,
                f"{prefix}_sum": 0.0,
                f"{prefix}_s05": 0,
                f"{prefix}_s08": 0,
            }

        try:
            out = self.matcher(
                {
                    "image0": to_device_dict(feats0, self.device),
                    "image1": to_device_dict(feats1, self.device),
                }
            )
            out = squeeze_batch_dict(detach_cpu_dict(out))
        except (IndexError, RuntimeError, ValueError):
            # Covers the LightGlue empty-dimension failure mode and any
            # occasional malformed output on hard negatives.
            return _zero_summary()

        def _to_match_tensor(x):
            if x is None:
                return torch.empty((0, 2), dtype=torch.long)
            if torch.is_tensor(x):
                return x.detach().cpu().long().reshape(-1, 2)
            if isinstance(x, (list, tuple)):
                if len(x) == 0:
                    return torch.empty((0, 2), dtype=torch.long)
                if len(x) == 1 and torch.is_tensor(x[0]):
                    return x[0].detach().cpu().long().reshape(-1, 2)
                return torch.as_tensor(x, dtype=torch.long).reshape(-1, 2)
            return torch.as_tensor(x, dtype=torch.long).reshape(-1, 2)

        def _to_score_tensor(x, n_matches: int):
            if x is None:
                return torch.ones((n_matches,), dtype=torch.float32)
            if torch.is_tensor(x):
                return x.detach().cpu().float().reshape(-1)
            if isinstance(x, (list, tuple)):
                if len(x) == 0:
                    return torch.ones((n_matches,), dtype=torch.float32)
                if len(x) == 1 and torch.is_tensor(x[0]):
                    return x[0].detach().cpu().float().reshape(-1)
                if len(x) == 1 and isinstance(x[0], (list, tuple, np.ndarray)):
                    return torch.as_tensor(x[0], dtype=torch.float32).reshape(-1)
                return torch.as_tensor(x, dtype=torch.float32).reshape(-1)
            return torch.as_tensor(x, dtype=torch.float32).reshape(-1)

        matches = _to_match_tensor(out.get("matches", None))
        scores = _to_score_tensor(
            out.get("scores", out.get("matching_scores", None)),
            n_matches=matches.shape[0],
        )

        nm = int(matches.shape[0])
        if scores.numel() != nm:
            scores = scores[:nm] if scores.numel() > nm else torch.ones((nm,), dtype=torch.float32)

        ratio = float(nm / max(1, min(nk0, nk1)))
        score_mean = float(scores.mean().item()) if nm > 0 else 0.0
        score_sum = float(scores.sum().item()) if nm > 0 else 0.0
        s05 = int((scores >= 0.5).sum().item()) if nm > 0 else 0
        s08 = int((scores >= 0.8).sum().item()) if nm > 0 else 0

        return {
            f"{prefix}_n": nm,
            f"{prefix}_ratio": ratio,
            f"{prefix}_mean": score_mean,
            f"{prefix}_sum": score_sum,
            f"{prefix}_s05": s05,
            f"{prefix}_s08": s08,
        }


class KorniaSIFTBranch:
    def __init__(self, num_features: int, device: torch.device):
        self.device = device
        self.extractor = KF.SIFTFeature(
            num_features=num_features,
            upright=False,
            rootsift=True,
            device=device,
        ).eval().to(device)

    @torch.inference_mode()
    def extract(self, image: torch.Tensor) -> Dict[str, Any]:
        x = image.unsqueeze(0).to(self.device, non_blocking=True)
        gray = K.color.rgb_to_grayscale(x)
        lafs, resp, desc = self.extractor(gray)
        return {
            "lafs": lafs.detach().cpu(),
            "responses": resp.detach().cpu(),
            "descriptors": desc.detach().cpu(),
            "hw": tuple(gray.shape[-2:]),
        }

    @torch.inference_mode()
    def match_summary(self, feats0: Dict[str, Any], feats1: Dict[str, Any], prefix: str, mode: str) -> Dict[str, float]:
        desc0 = feats0["descriptors"][0].to(self.device, non_blocking=True)
        desc1 = feats1["descriptors"][0].to(self.device, non_blocking=True)
        lafs0 = feats0["lafs"].to(self.device, non_blocking=True)
        lafs1 = feats1["lafs"].to(self.device, non_blocking=True)

        if mode == "adalam":
            dists, idxs = KF.match_adalam(
                desc0,
                desc1,
                lafs0,
                lafs1,
                hw1=feats0["hw"],
                hw2=feats1["hw"],
            )
        elif mode == "fginn":
            dists, idxs = KF.match_fginn(desc0, desc1, lafs0, lafs1, th=0.95, spatial_th=10.0)
        else:
            raise ValueError(mode)

        d = dists.view(-1).detach().cpu().numpy() if len(dists) else np.array([], dtype=np.float32)
        nm = int(idxs.shape[0])
        nk0 = int(desc0.shape[0])
        nk1 = int(desc1.shape[0])
        ratio = float(nm / max(1, min(nk0, nk1)))
        dmean = float(d.mean()) if nm > 0 else 9.0
        dmed = float(np.median(d)) if nm > 0 else 9.0
        inv = float((1.0 / (1e-6 + d)).mean()) if nm > 0 else 0.0
        return {
            f"{prefix}_n": nm,
            f"{prefix}_ratio": ratio,
            f"{prefix}_dmean": dmean,
            f"{prefix}_dmed": dmed,
            f"{prefix}_inv": inv,
        }


class LocalFeatureStore:
    def __init__(
        self,
        root_dir: str,
        max_side: int,
        max_kp: int,
        active_branches: Iterable[str],
        device: torch.device,
    ):
        self.root_dir = root_dir
        self.max_side = max_side
        self.device = device
        self.active_branches = tuple(active_branches)
        self.image_cache: Dict[str, torch.Tensor] = {}
        self.feature_cache: Dict[Tuple[str, str], Dict[str, Any]] = {}

        self.lg_branches: Dict[str, OfficialLightGlueBranch] = {}
        if "lg_superpoint" in self.active_branches:
            self.lg_branches["lg_superpoint"] = OfficialLightGlueBranch("superpoint", max_kp, device)
        if "lg_disk" in self.active_branches:
            self.lg_branches["lg_disk"] = OfficialLightGlueBranch("disk", max_kp, device)
        if "lg_aliked" in self.active_branches:
            self.lg_branches["lg_aliked"] = OfficialLightGlueBranch("aliked", max_kp, device)
        if "lg_sift" in self.active_branches:
            self.lg_branches["lg_sift"] = OfficialLightGlueBranch("sift", max_kp, device)

        self.k_sift = None
        if any(b in self.active_branches for b in ("k_sift_adalam", "k_sift_fginn")):
            self.k_sift = KorniaSIFTBranch(max_kp, device)

    def get_image(self, rel_path: str) -> torch.Tensor:
        if rel_path not in self.image_cache:
            abs_path = os.path.join(self.root_dir, rel_path)
            self.image_cache[rel_path] = load_rgb_tensor(abs_path, max_side=self.max_side)
        return self.image_cache[rel_path]

    def _extract(self, rel_path: str, branch: str) -> Dict[str, Any]:
        image = self.get_image(rel_path)
        if branch in self.lg_branches:
            return self.lg_branches[branch].extract(image)
        if branch in ("k_sift_adalam", "k_sift_fginn"):
            if self.k_sift is None:
                raise RuntimeError("Kornia SIFT branch not initialized")
            return self.k_sift.extract(image)
        raise ValueError(branch)

    def get(self, rel_path: str, branch: str) -> Dict[str, Any]:
        key = (rel_path, branch)
        if key not in self.feature_cache:
            self.feature_cache[key] = self._extract(rel_path, branch)
        return self.feature_cache[key]

    def summarize_pair(self, path0: str, path1: str) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for name, branch in self.lg_branches.items():
            f0 = self.get(path0, name)
            f1 = self.get(path1, name)
            try:
                out.update(branch.match_summary(f0, f1, prefix=name))
            except Exception:
                out.update(
                    {
                        f"{name}_n": 0,
                        f"{name}_ratio": 0.0,
                        f"{name}_mean": 0.0,
                        f"{name}_sum": 0.0,
                        f"{name}_s05": 0,
                        f"{name}_s08": 0,
                    }
                )

        if self.k_sift is not None:
            f0s = self.get(path0, "k_sift_adalam")
            f1s = self.get(path1, "k_sift_adalam")
            if "k_sift_adalam" in self.active_branches:
                out.update(self.k_sift.match_summary(f0s, f1s, prefix="k_sift_adalam", mode="adalam"))
            if "k_sift_fginn" in self.active_branches:
                out.update(self.k_sift.match_summary(f0s, f1s, prefix="k_sift_fginn", mode="fginn"))
        return out


# -----------------------------------------------------------------------------
# Retrieval helpers
# -----------------------------------------------------------------------------


@torch.inference_mode()
def topk_search_gpu(
    query_feats: torch.Tensor,
    gallery_feats: torch.Tensor,
    k: int,
    exclude_self: bool = False,
    same_collection: bool = False,
    chunk_size: int = RETRIEVAL_CHUNK_SIZE,
) -> Tuple[np.ndarray, np.ndarray]:
    n_query = int(query_feats.shape[0])
    n_gallery = int(gallery_feats.shape[0])
    if n_query == 0 or n_gallery == 0 or k <= 0:
        return (
            np.empty((n_query, 0), dtype=np.int32),
            np.empty((n_query, 0), dtype=np.float32),
        )

    effective_k = n_gallery - 1 if exclude_self and same_collection else n_gallery
    effective_k = min(k, effective_k)
    if effective_k <= 0:
        return (
            np.empty((n_query, 0), dtype=np.int32),
            np.empty((n_query, 0), dtype=np.float32),
        )

    gallery = gallery_feats.to(DEVICE, dtype=torch.float32, non_blocking=True)
    gallery_t = gallery.t().contiguous()

    idx_chunks: List[np.ndarray] = []
    sim_chunks: List[np.ndarray] = []
    for start in range(0, n_query, chunk_size):
        end = min(n_query, start + chunk_size)
        q = query_feats[start:end].to(DEVICE, dtype=torch.float32, non_blocking=True)
        sims = q @ gallery_t

        if exclude_self and same_collection:
            local_rows = torch.arange(end - start, device=sims.device)
            global_cols = torch.arange(start, end, device=sims.device)
            sims[local_rows, global_cols] = -1e9

        vals, idx = torch.topk(sims, k=effective_k, dim=1, largest=True, sorted=True)
        idx_chunks.append(idx.cpu().numpy().astype(np.int32, copy=False))
        sim_chunks.append(vals.cpu().numpy().astype(np.float32, copy=False))

        del q, sims, vals, idx

    del gallery, gallery_t
    return np.concatenate(idx_chunks, axis=0), np.concatenate(sim_chunks, axis=0)


def build_neighbor_sets(knn_idx: np.ndarray) -> List[set]:
    return [set(map(int, row.tolist())) for row in knn_idx]


def unique_sym_pairs(knn_idx: np.ndarray, knn_sim: np.ndarray) -> List[Tuple[int, int, float, int]]:
    seen = set()
    pairs: List[Tuple[int, int, float, int]] = []
    for i, row in enumerate(knn_idx):
        for rank, j in enumerate(row):
            j = int(j)
            if i == j:
                continue
            a, b = (i, j) if i < j else (j, i)
            if (a, b) in seen:
                continue
            seen.add((a, b))
            pairs.append((a, b, float(knn_sim[i, rank]), rank))
    return pairs


def directed_pairs(knn_idx: np.ndarray, knn_sim: np.ndarray) -> List[Tuple[int, int, float, int]]:
    pairs: List[Tuple[int, int, float, int]] = []
    for i, row in enumerate(knn_idx):
        for rank, j in enumerate(row):
            pairs.append((i, int(j), float(knn_sim[i, rank]), rank))
    return pairs


# -----------------------------------------------------------------------------
# Pair feature construction
# -----------------------------------------------------------------------------


def orientation_features(a: Any, b: Any) -> Tuple[int, int]:
    if pd.isna(a) or pd.isna(b):
        return 0, 1
    return int(str(a) == str(b)), 0


def common_neighbor_count(i: int, j: int, nbrs: List[set]) -> int:
    return len(nbrs[i].intersection(nbrs[j]))


def build_pair_df(
    left_meta: pd.DataFrame,
    right_meta: pd.DataFrame,
    pairs: List[Tuple[int, int, float, int]],
    local_store: LocalFeatureStore,
    neighbor_sets: Optional[List[set]] = None,
    symmetric: bool = False,
    with_label: bool = False,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    if len(pairs) == 0:
        return pd.DataFrame(rows)

    for i, j, sim_global, rank_ij in tqdm(pairs, leave=False):
        row_i = left_meta.iloc[i]
        row_j = right_meta.iloc[j]

        orient_same, orient_missing = orientation_features(
            row_i.get("orientation", np.nan),
            row_j.get("orientation", np.nan),
        )

        feats: Dict[str, Any] = {
            "i": i,
            "j": j,
            "sim_global": float(sim_global),
            "rank_ij": int(rank_ij),
            "orient_same": orient_same,
            "orient_missing": orient_missing,
        }

        if symmetric and neighbor_sets is not None:
            feats["mutual_topk"] = int((j in neighbor_sets[i]) and (i in neighbor_sets[j]))
            feats["common_nbrs"] = int(common_neighbor_count(i, j, neighbor_sets))
        else:
            feats["mutual_topk"] = 0
            feats["common_nbrs"] = 0

        feats.update(local_store.summarize_pair(row_i["path"], row_j["path"]))

        if with_label:
            feats["label"] = int(row_i["identity"] == row_j["identity"])

        rows.append(feats)
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Pair model
# -----------------------------------------------------------------------------

NON_FEATURE_COLS = {"i", "j", "label", "train_identity", "component"}


def get_feature_cols(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if c not in NON_FEATURE_COLS]


def ensure_feature_cols(df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
    out = df.copy()
    for c in feature_cols:
        if c not in out.columns:
            out[c] = 0.0
    return out


def safe_train_calib_split(
    df: pd.DataFrame,
    test_size: float = 0.20,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = df.fillna(0.0).reset_index(drop=True)
    if len(df) < 10 or df["label"].nunique() < 2:
        return df, pd.DataFrame(columns=df.columns)
    vc = df["label"].value_counts()
    if vc.min() < 2:
        return df, pd.DataFrame(columns=df.columns)
    train_df, calib_df = train_test_split(
        df, test_size=test_size, stratify=df["label"], random_state=SEED
    )
    return train_df.reset_index(drop=True), calib_df.reset_index(drop=True)


def fit_pair_model_with_species_calibration(
    pair_dfs_by_species: Dict[str, pd.DataFrame],
):
    available = {
        species: df.fillna(0.0).reset_index(drop=True)
        for species, df in pair_dfs_by_species.items()
        if len(df)
    }
    if not available:
        raise RuntimeError("No labeled train pairs were created. Cannot train pair model.")

    feature_cols = get_feature_cols(pd.concat(list(available.values()), ignore_index=True))

    pooled_train_parts: List[pd.DataFrame] = []
    pooled_calib_parts: List[pd.DataFrame] = []
    per_species_calib: Dict[str, pd.DataFrame] = {}

    for species, sp_df in available.items():
        tr_df, ca_df = safe_train_calib_split(sp_df, test_size=0.20)
        pooled_train_parts.append(tr_df)
        if len(ca_df):
            pooled_calib_parts.append(ca_df)
            per_species_calib[species] = ca_df

    pooled_train_df = pd.concat(pooled_train_parts, ignore_index=True)
    model = lgb.LGBMClassifier(**PAIR_MODEL_PARAMS)
    model.fit(pooled_train_df[feature_cols], pooled_train_df["label"])

    global_iso = IsotonicRegression(out_of_bounds="clip")
    if len(pooled_calib_parts):
        pooled_calib_df = pd.concat(pooled_calib_parts, ignore_index=True)
        pooled_raw = model.predict_proba(pooled_calib_df[feature_cols])[:, 1]
        if pooled_calib_df["label"].nunique() >= 2:
            global_iso.fit(pooled_raw, pooled_calib_df["label"].values)
        else:
            global_iso.fit(np.array([0.0, 1.0]), np.array([0.0, 1.0]))
    else:
        global_iso.fit(np.array([0.0, 1.0]), np.array([0.0, 1.0]))

    species_iso: Dict[str, IsotonicRegression] = {}
    for species, ca_df in per_species_calib.items():
        if ca_df["label"].nunique() < 2:
            species_iso[species] = global_iso
            continue
        raw = model.predict_proba(ca_df[feature_cols])[:, 1]
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(raw, ca_df["label"].values)
        species_iso[species] = iso

    for species in available:
        species_iso.setdefault(species, global_iso)

    return model, global_iso, species_iso, feature_cols


def predict_pair_prob(model, iso, df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
    out = ensure_feature_cols(df, feature_cols)
    if len(out) == 0:
        out["p_same"] = pd.Series(dtype=np.float32)
        return out
    raw = model.predict_proba(out[feature_cols].fillna(0.0))[:, 1]
    out["p_same"] = iso.transform(raw)
    return out


def compute_ari(labels_true: Iterable[Any], labels_pred: Iterable[Any]) -> float:
    y_true = pd.factorize(pd.Series(list(labels_true)).astype(str))[0]
    y_pred = pd.factorize(pd.Series(list(labels_pred)).astype(str))[0]
    return float(adjusted_rand_score(y_true, y_pred))


# -----------------------------------------------------------------------------
# Graph + known-identity attachment
# -----------------------------------------------------------------------------


class UnionFind:
    def __init__(self, n: int):
        self.parent = np.arange(n)
        self.size = np.ones(n, dtype=np.int32)

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = int(self.parent[x])
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]


def _edge_keep_mask(pair_df: pd.DataFrame, cfg: Dict[str, Any]) -> np.ndarray:
    if len(pair_df) == 0:
        return np.zeros((0,), dtype=bool)

    lg_support_cols = [
        f"{b}_s08"
        for b in ACTIVE_LOCAL_BRANCHES
        if b.startswith("lg_") and f"{b}_s08" in pair_df.columns
    ]
    k_support_cols = [
        f"{b}_n"
        for b in ACTIVE_LOCAL_BRANCHES
        if b.startswith("k_") and f"{b}_n" in pair_df.columns
    ]

    lg_support = (
        pair_df[lg_support_cols].max(axis=1).to_numpy(np.float32)
        if lg_support_cols
        else np.zeros(len(pair_df), dtype=np.float32)
    )
    k_support = (
        pair_df[k_support_cols].max(axis=1).to_numpy(np.float32)
        if k_support_cols
        else np.zeros(len(pair_df), dtype=np.float32)
    )

    core = pair_df["p_same"].to_numpy(np.float32) >= float(cfg["tau_core"])
    expand = (
        (pair_df["p_same"].to_numpy(np.float32) >= float(cfg["tau_expand"]))
        & (pair_df["mutual_topk"].to_numpy(np.int32) == 1)
        & (pair_df["common_nbrs"].to_numpy(np.int32) >= int(cfg["min_common_nbrs"]))
        & (
            (lg_support >= int(cfg["min_lg_strong_matches"]))
            | (k_support >= int(cfg["min_k_matches"]))
        )
    )
    return core | expand


def cluster_test_pairs_cc(pair_df: pd.DataFrame, n_test: int, cfg: Dict[str, Any]) -> np.ndarray:
    if len(pair_df) == 0:
        return np.arange(n_test, dtype=np.int32)

    uf = UnionFind(n_test)
    keep = _edge_keep_mask(pair_df, cfg)
    kept_df = pair_df.loc[keep].sort_values("p_same", ascending=False)

    for r in kept_df.itertuples(index=False):
        uf.union(int(r.i), int(r.j))

    labels = np.array([uf.find(i) for i in range(n_test)], dtype=np.int32)
    labels = pd.factorize(labels)[0]
    return labels


def cluster_test_pairs_leiden(pair_df: pd.DataFrame, n_test: int, cfg: Dict[str, Any]) -> np.ndarray:
    if len(pair_df) == 0:
        return np.arange(n_test, dtype=np.int32)

    keep = _edge_keep_mask(pair_df, cfg)
    kept_df = pair_df.loc[keep, ["i", "j", "p_same", "mutual_topk", "common_nbrs"]].copy()
    if len(kept_df) == 0:
        return np.arange(n_test, dtype=np.int32)

    floor = float(cfg.get("leiden_edge_floor", cfg["tau_expand"]))
    weights = np.clip(kept_df["p_same"].to_numpy(np.float64) - floor, 1e-6, None)
    weights *= 1.0 + 0.05 * kept_df["mutual_topk"].to_numpy(np.float64)
    weights *= 1.0 + 0.02 * np.clip(kept_df["common_nbrs"].to_numpy(np.float64), 0, 5)

    edges = [tuple(x) for x in kept_df[["i", "j"]].to_numpy(np.int32).tolist()]
    graph = ig.Graph(n=n_test, edges=edges, directed=False)
    graph.es["weight"] = weights.tolist()

    partition = la.find_partition(
        graph,
        la.CPMVertexPartition,
        weights="weight",
        resolution_parameter=float(cfg.get("leiden_resolution", 0.03)),
        n_iterations=int(cfg.get("leiden_n_iterations", -1)),
        max_comm_size=int(cfg.get("leiden_max_comm_size", 0)),
        seed=SEED,
    )
    labels = np.asarray(partition.membership, dtype=np.int32)
    return pd.factorize(labels)[0].astype(np.int32)


def cluster_test_pairs(pair_df: pd.DataFrame, n_test: int, cfg: Dict[str, Any]) -> np.ndarray:
    method = cfg.get("cluster_method", "leiden")
    if method == "cc":
        return cluster_test_pairs_cc(pair_df, n_test, cfg)
    if method == "leiden":
        return cluster_test_pairs_leiden(pair_df, n_test, cfg)
    raise ValueError(f"Unknown cluster_method={method}")


def attach_components_to_known(
    comp_labels: np.ndarray,
    pair_tg: pd.DataFrame,
    train_meta: pd.DataFrame,
    cfg: Dict[str, Any],
) -> Dict[int, str]:
    if len(pair_tg) == 0 or len(train_meta) == 0:
        return {}

    out = pair_tg.copy()
    out["component"] = comp_labels[out["i"].values]
    out["train_identity"] = train_meta.iloc[out["j"].values]["identity"].values

    agg = (
        out.groupby(["component", "train_identity"])["p_same"]
        .agg(pmax="max", pmean="mean", support="count")
        .reset_index()
    )

    comp_attach: Dict[int, str] = {}
    for comp, g in agg.groupby("component"):
        g = g.sort_values(["pmax", "pmean"], ascending=False).reset_index(drop=True)
        best = g.iloc[0]
        second = g.iloc[1]["pmax"] if len(g) > 1 else 0.0
        ok = (
            best["pmax"] >= cfg["known_attach_p"]
            and (best["pmax"] - second) >= cfg["known_attach_margin"]
            and int(best["support"]) >= cfg["known_attach_support"]
        )
        if ok:
            comp_attach[int(comp)] = str(best["train_identity"])
    return comp_attach


def make_submission_labels(
    species: str,
    test_meta: pd.DataFrame,
    comp_labels: np.ndarray,
    train_meta: pd.DataFrame,
    comp_attach: Dict[int, str],
) -> pd.DataFrame:
    known_ids: List[str] = []
    if len(train_meta):
        known_ids = sorted(train_meta["identity"].dropna().unique().tolist())
    known_to_cid = {ident: idx for idx, ident in enumerate(known_ids)}

    novel_comp_ids = sorted(set(comp_labels.tolist()) - set(comp_attach.keys()))
    next_id = len(known_to_cid)
    novel_to_cid = {comp: next_id + k for k, comp in enumerate(novel_comp_ids)}

    final_cluster = []
    for comp in comp_labels:
        if comp in comp_attach:
            cid = known_to_cid[comp_attach[comp]]
        else:
            cid = novel_to_cid[int(comp)]
        final_cluster.append(f"cluster_{species}_{cid}")

    return pd.DataFrame(
        {
            "image_id": test_meta["image_id"].values,
            "cluster": final_cluster,
        }
    )


# -----------------------------------------------------------------------------
# Train-pair construction
# -----------------------------------------------------------------------------


def build_labeled_pairs_for_species(
    train_meta: pd.DataFrame,
    train_feats: torch.Tensor,
    cfg: Dict[str, Any],
    local_store: LocalFeatureStore,
) -> pd.DataFrame:
    if len(train_meta) < 2 or cfg["train_pair_topk"] <= 0:
        return pd.DataFrame()

    idx, sims = topk_search_gpu(
        train_feats,
        train_feats,
        k=min(cfg["train_pair_topk"], max(1, len(train_meta) - 1)),
        exclude_self=True,
        same_collection=True,
    )
    nbrs = build_neighbor_sets(idx)

    selected: List[Tuple[int, int, float, int]] = []
    seen = set()

    for i, row in enumerate(idx):
        pos_ct = 0
        neg_ct = 0
        for rank, j in enumerate(row):
            j = int(j)
            if i == j:
                continue
            a, b = (i, j) if i < j else (j, i)
            if (a, b) in seen:
                continue
            seen.add((a, b))

            same = int(train_meta.iloc[a]["identity"] == train_meta.iloc[b]["identity"])
            if same and pos_ct < cfg["max_pos_per_img"]:
                selected.append((a, b, float(sims[i, rank]), rank))
                pos_ct += 1
            elif (not same) and neg_ct < cfg["max_neg_per_img"]:
                selected.append((a, b, float(sims[i, rank]), rank))
                neg_ct += 1

    return build_pair_df(
        left_meta=train_meta,
        right_meta=train_meta,
        pairs=selected,
        local_store=local_store,
        neighbor_sets=nbrs,
        symmetric=True,
        with_label=True,
    )


def build_scored_species_pairs(
    sp_train: pd.DataFrame,
    sp_test: pd.DataFrame,
    train_feats: Optional[torch.Tensor],
    test_feats: torch.Tensor,
    cfg: Dict[str, Any],
    local_store: LocalFeatureStore,
    pair_model,
    pair_iso,
    pair_feature_cols: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    # Broad retrieval for graph context.
    tt_idx_full, tt_sim_full = topk_search_gpu(
        test_feats,
        test_feats,
        k=cfg["retrieval_k_test"],
        exclude_self=True,
        same_collection=True,
    )
    tt_nbrs = build_neighbor_sets(tt_idx_full)

    # Narrow shortlist for expensive local matching.
    pair_k_test = min(cfg["pair_k_test"], tt_idx_full.shape[1]) if tt_idx_full.ndim == 2 else 0
    tt_pairs = (
        unique_sym_pairs(tt_idx_full[:, :pair_k_test], tt_sim_full[:, :pair_k_test])
        if pair_k_test > 0
        else []
    )

    pair_tt = build_pair_df(
        left_meta=sp_test,
        right_meta=sp_test,
        pairs=tt_pairs,
        local_store=local_store,
        neighbor_sets=tt_nbrs,
        symmetric=True,
        with_label=False,
    )
    pair_tt = predict_pair_prob(pair_model, pair_iso, pair_tt, pair_feature_cols)

    pair_tg = pd.DataFrame()
    if train_feats is not None and len(sp_train) and cfg["retrieval_k_train"] > 0 and cfg["pair_k_train"] > 0:
        tg_idx_full, tg_sim_full = topk_search_gpu(
            test_feats,
            train_feats,
            k=cfg["retrieval_k_train"],
            exclude_self=False,
            same_collection=False,
        )
        pair_k_train = min(cfg["pair_k_train"], tg_idx_full.shape[1]) if tg_idx_full.ndim == 2 else 0
        tg_pairs = (
            directed_pairs(tg_idx_full[:, :pair_k_train], tg_sim_full[:, :pair_k_train])
            if pair_k_train > 0
            else []
        )
        pair_tg = build_pair_df(
            left_meta=sp_test,
            right_meta=sp_train,
            pairs=tg_pairs,
            local_store=local_store,
            neighbor_sets=None,
            symmetric=False,
            with_label=False,
        )
        pair_tg = predict_pair_prob(pair_model, pair_iso, pair_tg, pair_feature_cols)

    return pair_tt, pair_tg


def make_species_prediction_from_scored_pairs(
    species: str,
    sp_train: pd.DataFrame,
    sp_test: pd.DataFrame,
    pair_tt: pd.DataFrame,
    pair_tg: pd.DataFrame,
    cfg: Dict[str, Any],
) -> pd.DataFrame:
    comp_labels = cluster_test_pairs(pair_tt, len(sp_test), cfg)
    comp_attach: Dict[int, str] = {}
    if len(sp_train) and len(pair_tg):
        comp_attach = attach_components_to_known(comp_labels, pair_tg, sp_train, cfg)

    return make_submission_labels(
        species=species,
        test_meta=sp_test,
        comp_labels=comp_labels,
        train_meta=sp_train,
        comp_attach=comp_attach,
    )


def make_identity_pseudoval_split(
    train_meta: pd.DataFrame,
    seed: int,
) -> Optional[Tuple[pd.DataFrame, pd.DataFrame]]:
    train_meta = train_meta.copy().reset_index(drop=True)
    if train_meta["identity"].nunique() < PSEUDOVAL_MIN_IDENTITIES:
        return None

    groups = train_meta["identity"].astype(str).values
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=PSEUDOVAL_NOVEL_ID_FRAC,
        random_state=seed,
    )
    try:
        known_pool_idx, novel_test_idx = next(
            splitter.split(np.zeros(len(train_meta)), groups=groups)
        )
    except ValueError:
        return None

    known_pool = train_meta.iloc[known_pool_idx].copy().reset_index(drop=True)
    novel_test = train_meta.iloc[novel_test_idx].copy().reset_index(drop=True)

    rng = np.random.RandomState(seed)
    pseudo_train_rows: List[int] = []
    known_test_rows: List[int] = []

    for _, g in known_pool.groupby("identity", sort=False):
        idxs = g.index.to_list()
        rng.shuffle(idxs)
        if len(idxs) >= 2:
            n_test = max(1, int(round(len(idxs) * PSEUDOVAL_KNOWN_TEST_FRAC)))
            n_test = min(n_test, len(idxs) - 1)
            known_test_rows.extend(idxs[:n_test])
            pseudo_train_rows.extend(idxs[n_test:])
        else:
            pseudo_train_rows.extend(idxs)

    if len(pseudo_train_rows) == 0:
        return None

    test_parts: List[pd.DataFrame] = []
    if len(known_test_rows):
        test_parts.append(known_pool.loc[known_test_rows].copy())
    if len(novel_test):
        test_parts.append(novel_test.copy())
    if not test_parts:
        return None

    pseudo_train = known_pool.loc[pseudo_train_rows].copy().reset_index(drop=True)
    pseudo_test = pd.concat(test_parts, ignore_index=True).reset_index(drop=True)
    if len(pseudo_test) == 0 or pseudo_test["identity"].nunique() < 2:
        return None
    return pseudo_train, pseudo_test


def iter_tuning_cfgs(base_cfg: Dict[str, Any]):
    grid = base_cfg.get("tune_grid", {})
    if not grid:
        yield dict(base_cfg)
        return

    keys = list(grid.keys())
    values = [v if isinstance(v, (list, tuple)) else [v] for v in grid.values()]
    seen = set()

    for combo in product(*values):
        cfg = dict(base_cfg)
        for k, v in zip(keys, combo):
            cfg[k] = v

        if cfg["pair_k_test"] > cfg["retrieval_k_test"]:
            continue
        if cfg["retrieval_k_train"] > 0 and cfg["pair_k_train"] > cfg["retrieval_k_train"]:
            continue
        if cfg["tau_expand"] > cfg["tau_core"]:
            continue
        if cfg.get("cluster_method", "leiden") == "leiden":
            cfg["leiden_edge_floor"] = float(cfg.get("leiden_edge_floor", cfg["tau_expand"]))

        key = tuple((k, cfg[k]) for k in sorted(cfg.keys()) if k != "tune_grid")
        if key in seen:
            continue
        seen.add(key)
        yield cfg


def tune_species_cfg(
    species: str,
    base_cfg: Dict[str, Any],
    sp_train: pd.DataFrame,
    train_feats: torch.Tensor,
    pair_model,
    pair_iso,
    pair_feature_cols: List[str],
) -> Tuple[Dict[str, Any], float]:
    if not PSEUDOVAL_ENABLED:
        return dict(base_cfg), float("nan")

    species_seed = PSEUDOVAL_RANDOM_STATE + sum(map(ord, species))
    split = make_identity_pseudoval_split(sp_train, seed=species_seed)
    if split is None:
        print(f"[TUNE] {species}: skipped (not enough labeled identities/images)")
        return dict(base_cfg), float("nan")

    pseudo_train, pseudo_test = split
    pseudo_train_feats = (
        train_feats[pseudo_train["feat_row"].tolist()] if len(pseudo_train) else None
    )
    pseudo_test_feats = train_feats[pseudo_test["feat_row"].tolist()]

    local_store = LocalFeatureStore(
        root_dir=ROOT_DIR,
        max_side=base_cfg["local_max_side"],
        max_kp=base_cfg["local_max_kp"],
        active_branches=ACTIVE_LOCAL_BRANCHES,
        device=DEVICE,
    )

    pair_cache: Dict[Tuple[int, int, int, int], Tuple[pd.DataFrame, pd.DataFrame]] = {}
    best_cfg = dict(base_cfg)
    best_score = -1.0

    for cfg in iter_tuning_cfgs(base_cfg):
        pair_key = (
            int(cfg["retrieval_k_test"]),
            int(cfg["pair_k_test"]),
            int(cfg["retrieval_k_train"]),
            int(cfg["pair_k_train"]),
        )
        if pair_key not in pair_cache:
            pair_cache[pair_key] = build_scored_species_pairs(
                sp_train=pseudo_train,
                sp_test=pseudo_test,
                train_feats=pseudo_train_feats,
                test_feats=pseudo_test_feats,
                cfg=cfg,
                local_store=local_store,
                pair_model=pair_model,
                pair_iso=pair_iso,
                pair_feature_cols=pair_feature_cols,
            )

        pair_tt, pair_tg = pair_cache[pair_key]
        pred_df = make_species_prediction_from_scored_pairs(
            species=species,
            sp_train=pseudo_train,
            sp_test=pseudo_test,
            pair_tt=pair_tt,
            pair_tg=pair_tg,
            cfg=cfg,
        )
        ari = compute_ari(pseudo_test["identity"].values, pred_df["cluster"].values)

        if ari > best_score:
            best_score = ari
            best_cfg = dict(cfg)

    print(
        f"[TUNE] {species}: pseudo-val ARI={best_score:.4f} | "
        f"tau_core={best_cfg['tau_core']:.3f} "
        f"tau_expand={best_cfg['tau_expand']:.3f} "
        f"leiden_resolution={best_cfg.get('leiden_resolution', float('nan')):.3f} "
        f"leiden_edge_floor={best_cfg.get('leiden_edge_floor', float('nan')):.3f}"
    )

    del local_store, pair_cache
    maybe_empty_cuda_cache()
    return best_cfg, best_score


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the AnimalCLEF 2026 local pipeline.")
    parser.add_argument(
        "--root-dir",
        default=DEFAULT_ROOT_DIR,
        help="Directory containing the extracted AnimalCLEF 2026 dataset files.",
    )
    parser.add_argument(
        "--output-csv",
        default=DEFAULT_OUTPUT_CSV,
        help="Where to write the submission CSV.",
    )
    return parser.parse_args()


def main() -> None:
    global ROOT_DIR

    args = parse_args()
    ROOT_DIR = args.root_dir

    print(f"Loading dataset from {ROOT_DIR}...")
    full_dataset = AnimalCLEF2026(root=ROOT_DIR, transform=None, load_label=True)
    meta = full_dataset.metadata.copy()

    # 1) Train pooled pair model and species-specific calibrators.
    train_pair_dfs_by_species: Dict[str, pd.DataFrame] = {}
    train_feature_cache: Dict[str, torch.Tensor] = {}
    species_train_meta_cache: Dict[str, pd.DataFrame] = {}
    generic_train_species = [s for s in meta["dataset"].unique() if s in SPECIES_CONFIG]

    for species in generic_train_species:
        cfg = SPECIES_CONFIG[species]
        sp_train = (
            meta[
                (meta["dataset"] == species)
                & (meta["split"] == "train")
                & (meta["identity"].notna())
            ]
            .copy()
            .reset_index()
            .rename(columns={"index": "orig_index"})
        )
        sp_train["feat_row"] = np.arange(len(sp_train))
        species_train_meta_cache[species] = sp_train
        if len(sp_train) < 2:
            continue

        print(f"[TRAIN] {species}")
        train_ds = full_dataset.get_subset(sp_train["orig_index"].values)
        global_model = get_model(cfg["model_type"])
        train_feats = extract_global_features(
            global_model, train_ds, cfg["model_type"], cfg["image_size"]
        )
        train_feature_cache[species] = train_feats

        local_store = LocalFeatureStore(
            root_dir=ROOT_DIR,
            max_side=cfg["local_max_side"],
            max_kp=cfg["local_max_kp"],
            active_branches=ACTIVE_LOCAL_BRANCHES,
            device=DEVICE,
        )

        train_pair_df = build_labeled_pairs_for_species(sp_train, train_feats, cfg, local_store)
        if len(train_pair_df):
            train_pair_dfs_by_species[species] = train_pair_df

        del train_ds, train_feats, local_store, train_pair_df
        maybe_empty_cuda_cache()

    if len(train_pair_dfs_by_species) == 0:
        raise RuntimeError("No labeled train pairs were created. Cannot train pair model.")

    pair_model, pair_iso_global, pair_iso_by_species, pair_feature_cols = (
        fit_pair_model_with_species_calibration(train_pair_dfs_by_species)
    )
    pair_train_count = sum(len(df) for df in train_pair_dfs_by_species.values())
    print(f"Pair model trained on {pair_train_count:,} labeled pairs.")
    print("Species-specific calibrators:", ", ".join(sorted(pair_iso_by_species.keys())))
    del train_pair_dfs_by_species
    maybe_empty_cuda_cache()

    # 1b) Pseudo-validation split by identity + per-species tuning.
    tuned_species_cfg: Dict[str, Dict[str, Any]] = {}
    if PSEUDOVAL_ENABLED:
        for species in generic_train_species:
            sp_train = species_train_meta_cache.get(species, None)
            train_feats = train_feature_cache.get(species, None)
            if sp_train is None or train_feats is None or len(sp_train) < 2:
                tuned_species_cfg[species] = dict(SPECIES_CONFIG[species])
                continue

            tuned_cfg, _ = tune_species_cfg(
                species=species,
                base_cfg=SPECIES_CONFIG[species],
                sp_train=sp_train,
                train_feats=train_feats,
                pair_model=pair_model,
                pair_iso=pair_iso_by_species.get(species, pair_iso_global),
                pair_feature_cols=pair_feature_cols,
            )
            tuned_species_cfg[species] = tuned_cfg
    else:
        tuned_species_cfg = {species: dict(cfg) for species, cfg in SPECIES_CONFIG.items()}

    # 2) Inference species by species.
    results: List[pd.DataFrame] = []

    test_all = meta[meta["split"] == "test"].copy()

    for species in test_all["dataset"].unique():
        cfg = dict(tuned_species_cfg.get(species, SPECIES_CONFIG[species]))
        print(f"[INFER] {species}")

        sp_train = species_train_meta_cache.get(species, None)
        if sp_train is None:
            sp_train = (
                meta[
                    (meta["dataset"] == species)
                    & (meta["split"] == "train")
                    & (meta["identity"].notna())
                ]
                .copy()
                .reset_index()
                .rename(columns={"index": "orig_index"})
            )
            sp_train["feat_row"] = np.arange(len(sp_train))

        sp_test = (
            meta[(meta["dataset"] == species) & (meta["split"] == "test")]
            .copy()
            .reset_index()
            .rename(columns={"index": "orig_index"})
        )

        test_ds = full_dataset.get_subset(sp_test["orig_index"].values)
        global_model = get_model(cfg["model_type"])
        test_feats = extract_global_features(
            global_model, test_ds, cfg["model_type"], cfg["image_size"]
        )

        train_feats = train_feature_cache.get(species, None)
        if train_feats is None and len(sp_train):
            train_ds = full_dataset.get_subset(sp_train["orig_index"].values)
            train_feats = extract_global_features(
                global_model, train_ds, cfg["model_type"], cfg["image_size"]
            )
            del train_ds

        local_store = LocalFeatureStore(
            root_dir=ROOT_DIR,
            max_side=cfg["local_max_side"],
            max_kp=cfg["local_max_kp"],
            active_branches=ACTIVE_LOCAL_BRANCHES,
            device=DEVICE,
        )

        pair_tt, pair_tg = build_scored_species_pairs(
            sp_train=sp_train,
            sp_test=sp_test,
            train_feats=train_feats,
            test_feats=test_feats,
            cfg=cfg,
            local_store=local_store,
            pair_model=pair_model,
            pair_iso=pair_iso_by_species.get(species, pair_iso_global),
            pair_feature_cols=pair_feature_cols,
        )
        pred_df = make_species_prediction_from_scored_pairs(
            species=species,
            sp_train=sp_train,
            sp_test=sp_test,
            pair_tt=pair_tt,
            pair_tg=pair_tg,
            cfg=cfg,
        )
        results.append(pred_df)

        del test_ds, test_feats, train_feats, local_store, pair_tt, pair_tg, pred_df
        maybe_empty_cuda_cache()

    # 3) Submission.
    preds = pd.concat(results, ignore_index=True)
    sample_sub = pd.read_csv(os.path.join(ROOT_DIR, "sample_submission.csv"))
    pred_map = dict(zip(preds["image_id"], preds["cluster"]))
    sample_sub["cluster"] = sample_sub["image_id"].map(pred_map).fillna("cluster_error_0")

    output_dir = os.path.dirname(args.output_csv)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    sample_sub.to_csv(args.output_csv, index=False)
    print(f"Wrote {args.output_csv}")


if __name__ == "__main__":
    main()
