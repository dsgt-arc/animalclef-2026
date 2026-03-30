from __future__ import annotations

import argparse
from dataclasses import dataclass, field, fields, is_dataclass
import importlib.util
import logging
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import minimize
from sklearn.cluster import AgglomerativeClustering
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
import yaml
from tqdm import tqdm

from animalclef_pipeline.config import LocalConfig, PreprocessingConfig, SalamanderSpotConfig
from animalclef_pipeline.data import (
    build_identity_grouped_kfold_split,
    list_dataset_bundles,
    load_competition_metadata,
)
from animalclef_pipeline.embed.megadescriptor import (
    build_megadescriptor_model,
    build_megadescriptor_transform,
)
from animalclef_pipeline.embed.miewid import MiewIdWrapper, build_miewid_transform
from animalclef_pipeline.eval.metrics import clustering_metrics
from animalclef_pipeline.match.kornia_backend import build_kornia_channels
from animalclef_pipeline.match.wildlife_backend import build_wildlife_tools_channels
from animalclef_pipeline.preprocess import build_dataset_pre_transform
from animalclef_pipeline.runtime_status import ExperimentStatusWriter
from animalclef_pipeline.stages.local_match_stage import run_local_matching
from animalclef_pipeline.utils import ensure_dir, set_seed, write_json


LOGGER = logging.getLogger("salamander_hybrid_arcface")
if not LOGGER.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("[%(asctime)s] %(message)s", "%Y-%m-%d %H:%M:%S"))
    LOGGER.addHandler(handler)
    LOGGER.setLevel(logging.INFO)
    LOGGER.propagate = False


@dataclass
class ExperimentConfig:
    name: str = "007-salamander-hybrid-arcface-sam3-probe"
    seed: int = 42


@dataclass
class DataConfig:
    root_dir: str = "~/scratch/animalclef2026"
    dataset: str = "SalamanderID2025"
    cv_n_splits: int = 5
    folds: list[int] = field(default_factory=lambda: [0])


@dataclass
class SalamanderPreprocessingConfig:
    mode: str = "sam3_masked_rgb_square_pad"
    seg_backend: str = "sam3"
    sam3_model_id: str = "facebook/sam3"
    seg_device: str = "cuda"
    seg_background_value: int = 0
    seg_crop_margin_frac: float = 0.08
    seg_min_mask_area_ratio: float = 0.0005


@dataclass
class GlobalConfig:
    enable_megadescriptor: bool = True
    enable_miew: bool = True
    megadescriptor_model: str = "hf-hub:BVRA/MegaDescriptor-L-384"
    miew_model_tag: str = "conservationxlabs/miewid-msv3"
    megadescriptor_dim: int = 1536
    miew_dim: int = 2152
    megadescriptor_image_size: int = 384
    miew_image_size: int = 440
    batch_size: int = 32
    tta_hflip: bool = False
    tta_vflip: bool = True
    resize_mode: str = "stretch"
    resize_pad_fill: int = 0


@dataclass
class CandidateConfig:
    top_k_miew: int = 200
    top_k_megadescriptor: int = 100
    top_k_arcface: int = 100
    use_arcface_candidates: bool = True


@dataclass
class LocalMatchingConfig:
    enabled: bool = True
    wildlife_tools_channels: list[str] = field(
        default_factory=lambda: [
            "wt_superpoint_lg",
            "wt_aliked_lg",
            "wt_disk_lg",
            "wt_sift_lg",
        ]
    )
    kornia_channels: list[str] = field(
        default_factory=lambda: [
            "kornia_keynet_adalam",
            "kornia_disk_adalam",
            "kornia_keynet_smnn",
            "kornia_disk_smnn",
        ]
    )
    local_resize_long_edge: int = 512
    local_max_kp: int = 2048
    kornia_max_kp: int = 2048
    pair_batch_size: int = 32
    pair_num_workers: int = 0
    count_thresholds: list[float] = field(default_factory=lambda: [0.3])
    match_score_mode: str = "matches"


@dataclass
class CalibrationConfig:
    enabled: bool = True


@dataclass
class XGBoostConfig:
    enabled: bool = True
    max_depth: int = 6
    eta: float = 0.15
    gamma: float = 2.0
    n_rounds: int = 300
    blend_alpha: float = 0.6


@dataclass
class FusionConfig:
    optimize_weights: bool = True
    xgboost: XGBoostConfig = field(default_factory=XGBoostConfig)


@dataclass
class ArcFaceConfig:
    enabled: bool = True
    embedding_dim: int = 3688
    s: float = 30.0
    m: float = 0.35
    warmup_epochs: int = 2
    finetune_epochs: int = 18
    warmup_lr: float = 1e-3
    lr: float = 5e-4
    weight_decay: float = 1e-4
    batch_size: int = 16


@dataclass
class ClusteringConfig:
    linkage: str = "average"


@dataclass
class RuntimeConfig:
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class OutputConfig:
    output_dir: str = (
        "experiments/10-species-specialized/007-salamander-hybrid-arcface-sam3-probe/artifacts/scout"
    )


@dataclass
class StandaloneHybridConfig:
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    data: DataConfig = field(default_factory=DataConfig)
    preprocessing: SalamanderPreprocessingConfig = field(default_factory=SalamanderPreprocessingConfig)
    global_: GlobalConfig = field(default_factory=GlobalConfig)
    candidates: CandidateConfig = field(default_factory=CandidateConfig)
    local: LocalMatchingConfig = field(default_factory=LocalMatchingConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    arcface: ArcFaceConfig = field(default_factory=ArcFaceConfig)
    clustering: ClusteringConfig = field(default_factory=ClusteringConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def resolve_paths(self) -> None:
        self.data.root_dir = str(Path(self.data.root_dir).expanduser())
        self.output.output_dir = str(Path(self.output.output_dir).expanduser())

    @property
    def global_model(self) -> GlobalConfig:
        return self.global_

    def to_dict(self) -> dict[str, Any]:
        out = {
            "experiment": self.experiment.__dict__,
            "data": self.data.__dict__,
            "preprocessing": self.preprocessing.__dict__,
            "global": self.global_.__dict__,
            "candidates": self.candidates.__dict__,
            "local": self.local.__dict__,
            "calibration": self.calibration.__dict__,
            "fusion": {
                "optimize_weights": self.fusion.optimize_weights,
                "xgboost": self.fusion.xgboost.__dict__,
            },
            "arcface": self.arcface.__dict__,
            "clustering": self.clustering.__dict__,
            "runtime": self.runtime.__dict__,
            "output": self.output.__dict__,
        }
        return out


def _update_dataclass(instance: Any, payload: Mapping[str, Any]) -> None:
    field_names = {f.name for f in fields(instance)}
    for key, value in payload.items():
        target_key = "global_" if key == "global" and "global_" in field_names else key
        if target_key not in field_names:
            continue
        current = getattr(instance, target_key)
        if is_dataclass(current) and isinstance(value, Mapping):
            _update_dataclass(current, value)
        else:
            setattr(instance, target_key, value)


def load_config(path: str | Path) -> StandaloneHybridConfig:
    cfg = StandaloneHybridConfig()
    with Path(path).expanduser().open("r", encoding="utf-8") as f:
        payload = yaml.safe_load(f) or {}
    if not isinstance(payload, Mapping):
        raise ValueError("Config root must be a mapping")
    _update_dataclass(cfg, payload)
    cfg.resolve_paths()
    return cfg


class CachedImageTensorDataset(Dataset):
    def __init__(self, images: Sequence[Image.Image], transform: Any):
        self.images = list(images)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> torch.Tensor:
        image = self.images[idx].copy()
        return self.transform(image)


class CachedArcFaceDataset(Dataset):
    def __init__(
        self,
        images: Sequence[Image.Image],
        labels: np.ndarray,
        *,
        mega_transform: Any,
        miew_transform: Any,
    ):
        self.images = list(images)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.mega_transform = mega_transform
        self.miew_transform = miew_transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        image = self.images[idx].copy()
        mega = self.mega_transform(image.copy())
        miew = self.miew_transform(image.copy())
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return mega, miew, label


def _safe_model_forward(model: nn.Module, batch: torch.Tensor) -> torch.Tensor:
    out = model(batch)
    if isinstance(out, (tuple, list)):
        out = out[0]
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        out = out.pooler_output
    elif hasattr(out, "last_hidden_state"):
        out = out.last_hidden_state[:, 0]
    if not torch.is_tensor(out):
        raise TypeError(f"Model forward returned unsupported type: {type(out)!r}")
    return out.float()


def _normalize_rows(array: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(array, axis=1, keepdims=True) + 1e-8
    return (array / norms).astype(np.float32)


def _repo_metric_payload(raw: dict[str, float]) -> dict[str, float]:
    out = {key: float(value) for key, value in raw.items()}
    out["ari_selected"] = float(raw["ari"])
    out["ari_agglo"] = float(raw["ari"])
    return out


def _aggregate_metric(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "median": float(np.median(arr)),
        "n": int(len(arr)),
    }


def _aggregate_numeric_dicts(values: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    keys = sorted(
        {
            str(key)
            for item in values
            for key, value in item.items()
            if value is not None and isinstance(value, (int, float))
        }
    )
    for key in keys:
        collected = [
            float(item[key])
            for item in values
            if key in item and item[key] is not None and isinstance(item[key], (int, float))
        ]
        if collected:
            out[key] = _aggregate_metric(collected)
    return out


def _resolve_device(requested: str) -> str:
    value = str(requested).strip().lower()
    if value.startswith("cuda") and not torch.cuda.is_available():
        LOGGER.warning("CUDA requested but unavailable; falling back to CPU.")
        return "cpu"
    return value or ("cuda" if torch.cuda.is_available() else "cpu")


def _cpu_thread_budget() -> int:
    for env_name in ("AC_NUM_THREADS", "SLURM_CPUS_PER_TASK"):
        raw = os.environ.get(env_name)
        if not raw:
            continue
        try:
            value = int(raw)
        except ValueError:
            continue
        if value > 0:
            return value
    detected = os.cpu_count()
    return int(detected) if detected and detected > 0 else 1


def _loader_num_workers(configured: int) -> int:
    value = int(configured)
    if value > 0:
        return value
    return _cpu_thread_budget()


def _preprocessing_config(cfg: StandaloneHybridConfig) -> PreprocessingConfig:
    return PreprocessingConfig(
        default_mode="none",
        dataset_modes={cfg.data.dataset: cfg.preprocessing.mode},
        seg_backend=cfg.preprocessing.seg_backend,
        sam3_model_id=cfg.preprocessing.sam3_model_id,
        seg_device=cfg.preprocessing.seg_device,
        seg_background_value=cfg.preprocessing.seg_background_value,
        seg_crop_margin_frac=cfg.preprocessing.seg_crop_margin_frac,
        seg_min_mask_area_ratio=cfg.preprocessing.seg_min_mask_area_ratio,
    )


def _local_config(cfg: StandaloneHybridConfig) -> LocalConfig:
    return LocalConfig(
        wildlife_tools_channels=list(cfg.local.wildlife_tools_channels),
        kornia_channels=list(cfg.local.kornia_channels),
        enable_loftr=False,
        local_resize_long_edge=int(cfg.local.local_resize_long_edge),
        local_max_kp=int(cfg.local.local_max_kp),
        kornia_max_kp=int(cfg.local.kornia_max_kp),
        pair_batch_size=int(cfg.local.pair_batch_size),
        pair_num_workers=int(cfg.local.pair_num_workers),
        count_thresholds=[float(x) for x in cfg.local.count_thresholds],
        confidence_features=[],
        match_score_mode=str(cfg.local.match_score_mode),
        skip_matching=not bool(cfg.local.enabled),
        salamander_spot=SalamanderSpotConfig(enabled=False),
    )


def _build_tta_transforms(
    *,
    transform_builder: Any,
    image_size: int,
    cfg: GlobalConfig,
) -> list[Any]:
    variants = [
        transform_builder(image_size, False, False, cfg.resize_mode, cfg.resize_pad_fill),
    ]
    if cfg.tta_hflip:
        variants.append(transform_builder(image_size, True, False, cfg.resize_mode, cfg.resize_pad_fill))
    if cfg.tta_vflip:
        variants.append(transform_builder(image_size, False, True, cfg.resize_mode, cfg.resize_pad_fill))
    if cfg.tta_hflip and cfg.tta_vflip:
        variants.append(transform_builder(image_size, True, True, cfg.resize_mode, cfg.resize_pad_fill))
    return variants


def _extract_embeddings_with_tta(
    *,
    images: Sequence[Image.Image],
    model: nn.Module,
    transforms: Sequence[Any],
    batch_size: int,
    num_workers: int,
    device: str,
    desc: str,
) -> np.ndarray:
    variant_embeddings: list[np.ndarray] = []
    model = model.eval().to(device)
    for transform in transforms:
        dataset = CachedImageTensorDataset(images, transform=transform)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        outputs: list[np.ndarray] = []
        for batch in tqdm(loader, desc=desc, leave=False):
            batch = batch.to(device)
            with torch.no_grad():
                emb = _safe_model_forward(model, batch)
                emb = F.normalize(emb, p=2, dim=1)
            outputs.append(emb.cpu().numpy().astype(np.float32))
        variant_embeddings.append(np.concatenate(outputs, axis=0))

    fused = np.mean(np.stack(variant_embeddings, axis=0), axis=0)
    return _normalize_rows(fused)


def load_preprocessed_images(
    *,
    meta_df: pd.DataFrame,
    root: str,
    pre_transform: Any | None,
    desc: str,
) -> list[Image.Image]:
    images: list[Image.Image] = []
    root_path = Path(root)
    for rel_path in tqdm(meta_df["path"].astype(str).tolist(), desc=desc):
        full_path = root_path / rel_path
        with Image.open(full_path) as img:
            image = img.convert("RGB").copy()
        if pre_transform is not None:
            image = pre_transform(image)
        if not isinstance(image, Image.Image):
            image = Image.fromarray(np.asarray(image))
        images.append(image.convert("RGB"))
    return images


class GlobalEmbedder:
    def __init__(self, cfg: StandaloneHybridConfig):
        self.cfg = cfg
        self.device = _resolve_device(cfg.runtime.device)
        self.mega_transforms = _build_tta_transforms(
            transform_builder=build_megadescriptor_transform,
            image_size=cfg.global_.megadescriptor_image_size,
            cfg=cfg.global_,
        )
        self.miew_transforms = _build_tta_transforms(
            transform_builder=build_miewid_transform,
            image_size=cfg.global_.miew_image_size,
            cfg=cfg.global_,
        )

    def extract(self, images: Sequence[Image.Image]) -> dict[str, np.ndarray]:
        LOGGER.info("Loading global embedding models.")
        mega_model: nn.Module | None = None
        miew_model: nn.Module | None = None
        embeddings: dict[str, np.ndarray] = {}

        if bool(self.cfg.global_.enable_megadescriptor):
            mega_model = build_megadescriptor_model(
                self.cfg.global_.megadescriptor_model,
                device=self.device,
            )
        if bool(self.cfg.global_.enable_miew):
            miew_model = MiewIdWrapper(self.cfg.global_.miew_model_tag).to(self.device).eval()
        if mega_model is None and miew_model is None:
            raise ValueError("At least one global backbone must be enabled.")

        num_workers = _loader_num_workers(int(self.cfg.local.pair_num_workers))
        try:
            if mega_model is not None:
                embeddings["megadesc"] = _extract_embeddings_with_tta(
                    images=images,
                    model=mega_model,
                    transforms=self.mega_transforms,
                    batch_size=int(self.cfg.global_.batch_size),
                    num_workers=num_workers,
                    device=self.device,
                    desc="MegaDescriptor embeddings",
                )
            if miew_model is not None:
                embeddings["miew"] = _extract_embeddings_with_tta(
                    images=images,
                    model=miew_model,
                    transforms=self.miew_transforms,
                    batch_size=int(self.cfg.global_.batch_size),
                    num_workers=num_workers,
                    device=self.device,
                    desc="Miew embeddings",
                )
        finally:
            if mega_model is not None:
                del mega_model
            if miew_model is not None:
                del miew_model
            if self.device.startswith("cuda"):
                torch.cuda.empty_cache()
        return embeddings


def _topk_from_similarity(sim_row: np.ndarray, index: int, k: int) -> np.ndarray:
    if k <= 0:
        return np.empty((0,), dtype=np.int64)
    n = int(sim_row.shape[0])
    if n <= 1:
        return np.empty((0,), dtype=np.int64)
    k_eff = min(int(k), n - 1)
    idx = np.argpartition(-sim_row, kth=min(k_eff, n - 1))[: k_eff + 1]
    idx = idx[idx != index]
    idx = idx[np.argsort(sim_row[idx])[::-1]]
    return idx[:k_eff].astype(np.int64)


def select_candidates(
    *,
    embeddings: dict[str, np.ndarray],
    arcface_embeddings: np.ndarray | None,
    cfg: CandidateConfig,
) -> tuple[np.ndarray, dict[str, Any]]:
    sims: dict[str, np.ndarray] = {}
    source_counts = {"miew": 0, "megadesc": 0, "arcface": 0}
    candidate_sources: list[tuple[str, int]] = []

    if "miew" in embeddings:
        sims["miew"] = embeddings["miew"] @ embeddings["miew"].T
        candidate_sources.append(("miew", int(cfg.top_k_miew)))
    if "megadesc" in embeddings:
        sims["megadesc"] = embeddings["megadesc"] @ embeddings["megadesc"].T
        candidate_sources.append(("megadesc", int(cfg.top_k_megadescriptor)))
    if arcface_embeddings is not None:
        sims["arcface"] = arcface_embeddings @ arcface_embeddings.T
        if bool(cfg.use_arcface_candidates):
            candidate_sources.append(("arcface", int(cfg.top_k_arcface)))

    if not sims:
        raise ValueError("No embedding sources available for candidate selection.")

    n_images = int(next(iter(sims.values())).shape[0])
    pairs: set[tuple[int, int]] = set()

    for i in range(n_images):
        for name, top_k in candidate_sources:
            idxs = _topk_from_similarity(sims[name][i], index=i, k=top_k)
            source_counts[name] += int(len(idxs))
            for j in idxs:
                pair = (i, int(j)) if i < int(j) else (int(j), i)
                if pair[0] != pair[1]:
                    pairs.add(pair)

    candidate_pairs = np.asarray(sorted(pairs), dtype=np.int64)
    possible_pairs = max(1, n_images * (n_images - 1) // 2)
    stats = {
        "n_images": n_images,
        "n_pairs": int(candidate_pairs.shape[0]),
        "density": float(candidate_pairs.shape[0] / possible_pairs),
        "source_neighbor_counts": source_counts,
    }
    return candidate_pairs, stats


def summarize_shortlist_true_pairs(
    *,
    labels: np.ndarray,
    candidate_pairs: np.ndarray,
) -> dict[str, float | int]:
    y = np.asarray(labels)
    if y.ndim != 1:
        raise ValueError(f"labels must be 1D, got shape {y.shape}")

    _, counts = np.unique(y, return_counts=True)
    total_true_pairs = int(np.sum(counts * (counts - 1) // 2))

    pairs = np.asarray(candidate_pairs, dtype=np.int64)
    if pairs.size == 0:
        shortlisted_true_pairs = 0
        shortlist_pair_count = 0
    else:
        if pairs.ndim != 2 or pairs.shape[1] != 2:
            raise ValueError(f"candidate_pairs must be shape (N, 2), got {pairs.shape}")
        lo = np.minimum(pairs[:, 0], pairs[:, 1])
        hi = np.maximum(pairs[:, 0], pairs[:, 1])
        valid = (lo >= 0) & (hi < y.shape[0]) & (lo < hi)
        if np.any(valid):
            canon = np.stack([lo[valid], hi[valid]], axis=1)
            canon = np.unique(canon, axis=0)
            shortlisted_true_pairs = int(np.sum(y[canon[:, 0]] == y[canon[:, 1]]))
            shortlist_pair_count = int(canon.shape[0])
        else:
            shortlisted_true_pairs = 0
            shortlist_pair_count = 0

    missed_true_pairs = max(0, total_true_pairs - shortlisted_true_pairs)
    return {
        "n_true_pairs_total": int(total_true_pairs),
        "n_true_pairs_in_shortlist": int(shortlisted_true_pairs),
        "n_true_pairs_missed": int(missed_true_pairs),
        "true_pair_shortlist_recall": float(shortlisted_true_pairs / max(1, total_true_pairs)),
        "shortlist_true_pair_rate": float(shortlisted_true_pairs / max(1, shortlist_pair_count)),
    }


class ConstantCalibrator:
    def __init__(self, value: float):
        self.value = float(value)

    def transform(self, values: np.ndarray) -> np.ndarray:
        return np.full_like(np.asarray(values, dtype=np.float32), self.value, dtype=np.float32)


class SafeIsotonicCalibrator:
    def __init__(self) -> None:
        self.calibrators: list[Any] = []

    def fit(self, scores: np.ndarray, labels: np.ndarray) -> None:
        self.calibrators = []
        labels = np.asarray(labels, dtype=np.float32)
        prior = float(labels.mean()) if labels.size else 0.0
        for col in range(scores.shape[1]):
            channel = np.asarray(scores[:, col], dtype=np.float32)
            channel = np.nan_to_num(channel, nan=0.0, posinf=0.0, neginf=0.0)
            if np.unique(labels).size < 2 or np.unique(channel).size < 2:
                self.calibrators.append(ConstantCalibrator(prior))
                continue
            reg = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            reg.fit(channel, labels)
            self.calibrators.append(reg)

    def transform(self, scores: np.ndarray) -> np.ndarray:
        out = np.zeros_like(scores, dtype=np.float32)
        for idx, calibrator in enumerate(self.calibrators):
            channel = np.asarray(scores[:, idx], dtype=np.float32)
            channel = np.nan_to_num(channel, nan=0.0, posinf=0.0, neginf=0.0)
            out[:, idx] = calibrator.transform(channel)
        return out


def _softmax(raw: np.ndarray) -> np.ndarray:
    shifted = raw - np.max(raw)
    weights = np.exp(shifted)
    denom = np.sum(weights)
    if denom <= 0:
        return np.full_like(raw, 1.0 / max(1, raw.size), dtype=np.float64)
    return weights / denom


def cluster_from_sparse_scores(
    *,
    n_images: int,
    candidate_pairs: np.ndarray,
    pair_scores: np.ndarray,
    threshold: float,
    linkage: str,
) -> np.ndarray:
    if n_images == 0:
        return np.empty((0,), dtype=np.int64)
    if n_images == 1:
        return np.zeros((1,), dtype=np.int64)

    sim = np.zeros((n_images, n_images), dtype=np.float32)
    for idx, (i, j) in enumerate(candidate_pairs):
        sim[int(i), int(j)] = float(pair_scores[idx])
        sim[int(j), int(i)] = float(pair_scores[idx])
    np.fill_diagonal(sim, 1.0)
    dist = 1.0 - np.clip(sim, 0.0, 1.0)
    np.fill_diagonal(dist, 0.0)

    clustering = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=float(max(0.0, 1.0 - threshold)),
        metric="precomputed",
        linkage=str(linkage),
    )
    return clustering.fit_predict(dist)


class PowellFusionOptimizer:
    def __init__(self, linkage: str):
        self.linkage = str(linkage)

    def _objective(
        self,
        params: np.ndarray,
        *,
        calibrated_scores: np.ndarray,
        candidate_pairs: np.ndarray,
        n_images: int,
        labels: np.ndarray,
    ) -> float:
        n_channels = calibrated_scores.shape[1]
        weights = _softmax(params[:n_channels])
        threshold = 1.0 / (1.0 + np.exp(-params[n_channels]))
        fused = calibrated_scores @ weights
        pred = cluster_from_sparse_scores(
            n_images=n_images,
            candidate_pairs=candidate_pairs,
            pair_scores=fused,
            threshold=threshold,
            linkage=self.linkage,
        )
        metrics = clustering_metrics(labels, pred)
        return -float(metrics["ari"])

    def optimize(
        self,
        *,
        calibrated_scores: np.ndarray,
        candidate_pairs: np.ndarray,
        n_images: int,
        labels: np.ndarray,
        channel_names: Sequence[str],
    ) -> tuple[dict[str, float], float, float]:
        n_channels = int(calibrated_scores.shape[1])
        x0 = np.zeros((n_channels + 1,), dtype=np.float64)
        try:
            objective = lambda params: self._objective(
                params,
                calibrated_scores=calibrated_scores,
                candidate_pairs=candidate_pairs,
                n_images=n_images,
                labels=labels,
            )
            result = minimize(
                objective,
                x0,
                method="Powell",
                options={"maxiter": 500, "disp": False},
            )
            best = result.x
            best_ari = -float(result.fun)
        except Exception as exc:
            LOGGER.warning("Powell fusion optimization failed (%s); using equal weights.", exc)
            best = x0
            best_ari = float("nan")

        weights = _softmax(best[:n_channels])
        threshold = float(1.0 / (1.0 + np.exp(-best[n_channels])))
        return (
            {str(name): float(weights[idx]) for idx, name in enumerate(channel_names)},
            threshold,
            best_ari,
        )


def _xgboost_available() -> bool:
    return importlib.util.find_spec("xgboost") is not None


class XGBoostPairwiseClassifier:
    def __init__(self, cfg: XGBoostConfig):
        self.cfg = cfg
        self.model: Any | None = None
        self.enabled = bool(cfg.enabled) and _xgboost_available()
        if bool(cfg.enabled) and not self.enabled:
            LOGGER.warning("xgboost is not installed in the project venv; disabling XGBoost refinement.")

    def compute_nn_overlaps(
        self,
        *,
        embeddings: dict[str, np.ndarray],
        candidate_pairs: np.ndarray,
        k: int = 10,
    ) -> np.ndarray:
        overlap_key = "miew" if "miew" in embeddings else "megadesc"
        sim = embeddings[overlap_key] @ embeddings[overlap_key].T
        nn_sets: list[set[int]] = []
        for idx in range(sim.shape[0]):
            nn_sets.append(set(_topk_from_similarity(sim[idx], index=idx, k=k).tolist()))
        overlaps = np.zeros((len(candidate_pairs),), dtype=np.float32)
        for row, (i, j) in enumerate(candidate_pairs):
            overlaps[row] = float(len(nn_sets[int(i)] & nn_sets[int(j)]))
        return overlaps

    def _pair_features(
        self,
        *,
        i: int,
        j: int,
        embeddings: dict[str, np.ndarray],
        fused_score: float,
        nn_overlap: float,
        arcface_embeddings: np.ndarray | None,
    ) -> np.ndarray:
        pieces: list[np.ndarray] = []
        scalar_features = [fused_score, nn_overlap]
        for key in ("megadesc", "miew"):
            if key not in embeddings:
                continue
            emb_i = embeddings[key][i]
            emb_j = embeddings[key][j]
            pieces.append(emb_i * emb_j)
            pieces.append(np.abs(emb_i - emb_j))
            scalar_features.append(float(emb_i @ emb_j))
        pieces.append(np.asarray(scalar_features, dtype=np.float32))
        if arcface_embeddings is not None:
            pieces.append(
                np.asarray(
                    [float(arcface_embeddings[i] @ arcface_embeddings[j])],
                    dtype=np.float32,
                )
            )
        return np.concatenate(pieces).astype(np.float32)

    def build_features(
        self,
        *,
        embeddings: dict[str, np.ndarray],
        candidate_pairs: np.ndarray,
        fused_scores: np.ndarray,
        nn_overlaps: np.ndarray,
        arcface_embeddings: np.ndarray | None,
    ) -> np.ndarray:
        rows = [
            self._pair_features(
                i=int(i),
                j=int(j),
                embeddings=embeddings,
                fused_score=float(fused_scores[idx]),
                nn_overlap=float(nn_overlaps[idx]),
                arcface_embeddings=arcface_embeddings,
            )
            for idx, (i, j) in enumerate(candidate_pairs)
        ]
        if not rows:
            global_dims = sum(int(embeddings[key].shape[1]) for key in ("megadesc", "miew") if key in embeddings)
            global_scalars = sum(1 for key in ("megadesc", "miew") if key in embeddings)
            width = int(
                global_dims * 2
                + 2
                + global_scalars
                + (1 if arcface_embeddings is not None else 0)
            )
            return np.zeros((0, width), dtype=np.float32)
        return np.stack(rows).astype(np.float32)

    def train(self, X: np.ndarray, y: np.ndarray) -> bool:
        if not self.enabled:
            return False
        if np.unique(y).size < 2:
            LOGGER.warning("Skipping XGBoost refinement because pair labels contain only one class.")
            return False
        import xgboost as xgb

        dtrain = xgb.DMatrix(X, label=y)
        params = {
            "max_depth": int(self.cfg.max_depth),
            "eta": float(self.cfg.eta),
            "gamma": float(self.cfg.gamma),
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "tree_method": "hist",
            "nthread": int(_cpu_thread_budget()),
            "verbosity": 0,
        }
        self.model = xgb.train(
            params,
            dtrain,
            num_boost_round=int(self.cfg.n_rounds),
            verbose_eval=False,
        )
        return True

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("XGBoost model has not been trained.")
        import xgboost as xgb

        dtest = xgb.DMatrix(X)
        return np.asarray(self.model.predict(dtest), dtype=np.float32)


class ArcFaceHead(nn.Module):
    def __init__(self, in_features: int, num_classes: int, *, s: float, m: float):
        super().__init__()
        self.s = float(s)
        self.m = float(m)
        self.weight = nn.Parameter(torch.empty(num_classes, in_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        x_norm = F.normalize(x, p=2, dim=1)
        w_norm = F.normalize(self.weight, p=2, dim=1)
        cosine = F.linear(x_norm, w_norm).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
        theta = torch.acos(cosine)
        target_logits = torch.cos(theta + self.m)
        one_hot = F.one_hot(labels, num_classes=self.weight.shape[0]).float()
        logits = cosine * (1.0 - one_hot) + target_logits * one_hot
        return logits * self.s


class DualBackboneArcFace(nn.Module):
    def __init__(self, cfg: StandaloneHybridConfig, num_classes: int):
        super().__init__()
        self.mega_backbone = build_megadescriptor_model(
            cfg.global_.megadescriptor_model,
            device="cpu",
        )
        self.miew_backbone = MiewIdWrapper(cfg.global_.miew_model_tag).model
        self.bn_mega = nn.BatchNorm1d(cfg.global_.megadescriptor_dim)
        self.bn_miew = nn.BatchNorm1d(cfg.global_.miew_dim)
        joint_dim = int(cfg.global_.megadescriptor_dim + cfg.global_.miew_dim)
        self.arcface = ArcFaceHead(
            joint_dim,
            num_classes,
            s=cfg.arcface.s,
            m=cfg.arcface.m,
        )

    def forward(
        self,
        mega_x: torch.Tensor,
        miew_x: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mega_feat = self.bn_mega(_safe_model_forward(self.mega_backbone, mega_x))
        miew_feat = self.bn_miew(_safe_model_forward(self.miew_backbone, miew_x))
        joint = torch.cat([mega_feat, miew_feat], dim=1)
        if labels is None:
            return F.normalize(joint, p=2, dim=1)
        return self.arcface(joint, labels)


class ArcFaceTrainer:
    def __init__(self, cfg: StandaloneHybridConfig):
        self.cfg = cfg
        self.device = _resolve_device(cfg.runtime.device)
        self.model: DualBackboneArcFace | None = None
        self.history: list[dict[str, float]] = []
        self.mega_transforms = _build_tta_transforms(
            transform_builder=build_megadescriptor_transform,
            image_size=cfg.global_.megadescriptor_image_size,
            cfg=cfg.global_,
        )
        self.miew_transforms = _build_tta_transforms(
            transform_builder=build_miewid_transform,
            image_size=cfg.global_.miew_image_size,
            cfg=cfg.global_,
        )

    def fit(self, images: Sequence[Image.Image], labels: np.ndarray) -> tuple[DualBackboneArcFace | None, list[dict[str, float]]]:
        if not bool(self.cfg.arcface.enabled):
            return None, []
        if not (bool(self.cfg.global_.enable_megadescriptor) and bool(self.cfg.global_.enable_miew)):
            LOGGER.warning(
                "Skipping ArcFace training because dual-backbone ArcFace requires both MegaDescriptor and Miew."
            )
            return None, []
        unique = np.unique(labels)
        if unique.size < 2:
            LOGGER.warning("Skipping ArcFace training because the training fold has fewer than 2 identities.")
            return None, []

        label_map = {label: idx for idx, label in enumerate(sorted(unique.tolist()))}
        encoded = np.asarray([label_map[int(label)] for label in labels], dtype=np.int64)

        mega_train_transform = build_megadescriptor_transform(
            self.cfg.global_.megadescriptor_image_size,
            False,
            False,
            self.cfg.global_.resize_mode,
            self.cfg.global_.resize_pad_fill,
        )
        miew_train_transform = build_miewid_transform(
            self.cfg.global_.miew_image_size,
            False,
            False,
            self.cfg.global_.resize_mode,
            self.cfg.global_.resize_pad_fill,
        )

        dataset = CachedArcFaceDataset(
            images,
            encoded,
            mega_transform=mega_train_transform,
            miew_transform=miew_train_transform,
        )
        loader = DataLoader(
            dataset,
            batch_size=int(self.cfg.arcface.batch_size),
            shuffle=True,
            num_workers=_loader_num_workers(int(self.cfg.local.pair_num_workers)),
            drop_last=False,
        )

        model = DualBackboneArcFace(self.cfg, num_classes=len(label_map)).to(self.device)
        for parameter in model.mega_backbone.parameters():
            parameter.requires_grad = False
        for parameter in model.miew_backbone.parameters():
            parameter.requires_grad = False

        warmup_params = [p for p in model.parameters() if p.requires_grad]
        warmup_optimizer = AdamW(
            warmup_params,
            lr=float(self.cfg.arcface.warmup_lr),
            weight_decay=float(self.cfg.arcface.weight_decay),
        )
        criterion = nn.CrossEntropyLoss()

        self.history = []
        total_epochs = int(self.cfg.arcface.warmup_epochs + self.cfg.arcface.finetune_epochs)
        epoch_index = 0

        def run_epoch(optimizer: torch.optim.Optimizer) -> float:
            model.train()
            running_loss = 0.0
            total_items = 0
            for mega_batch, miew_batch, label_batch in loader:
                mega_batch = mega_batch.to(self.device)
                miew_batch = miew_batch.to(self.device)
                label_batch = label_batch.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(mega_batch, miew_batch, labels=label_batch)
                loss = criterion(logits, label_batch)
                loss.backward()
                optimizer.step()
                batch_size = int(label_batch.shape[0])
                running_loss += float(loss.item()) * batch_size
                total_items += batch_size
            return float(running_loss / max(1, total_items))

        for _ in range(int(self.cfg.arcface.warmup_epochs)):
            epoch_index += 1
            loss = run_epoch(warmup_optimizer)
            self.history.append({"epoch": float(epoch_index), "loss": loss, "phase": "warmup"})
            LOGGER.info("ArcFace warmup epoch %s/%s loss=%.4f", epoch_index, total_epochs, loss)

        for parameter in model.parameters():
            parameter.requires_grad = True
        finetune_optimizer = AdamW(
            model.parameters(),
            lr=float(self.cfg.arcface.lr),
            weight_decay=float(self.cfg.arcface.weight_decay),
        )

        for _ in range(int(self.cfg.arcface.finetune_epochs)):
            epoch_index += 1
            loss = run_epoch(finetune_optimizer)
            self.history.append({"epoch": float(epoch_index), "loss": loss, "phase": "finetune"})
            LOGGER.info("ArcFace finetune epoch %s/%s loss=%.4f", epoch_index, total_epochs, loss)

        model.eval()
        self.model = model
        return model, list(self.history)

    def extract(self, images: Sequence[Image.Image]) -> np.ndarray | None:
        if self.model is None:
            return None
        variant_embeddings: list[np.ndarray] = []
        self.model.eval()
        for mega_transform, miew_transform in zip(self.mega_transforms, self.miew_transforms):
            dataset = CachedArcFaceDataset(
                images,
                np.zeros((len(images),), dtype=np.int64),
                mega_transform=mega_transform,
                miew_transform=miew_transform,
            )
            loader = DataLoader(
                dataset,
                batch_size=int(self.cfg.arcface.batch_size),
                shuffle=False,
                num_workers=_loader_num_workers(int(self.cfg.local.pair_num_workers)),
                drop_last=False,
            )
            outputs: list[np.ndarray] = []
            for mega_batch, miew_batch, _ in tqdm(loader, desc="ArcFace embeddings", leave=False):
                mega_batch = mega_batch.to(self.device)
                miew_batch = miew_batch.to(self.device)
                with torch.no_grad():
                    emb = self.model(mega_batch, miew_batch, labels=None)
                outputs.append(emb.cpu().numpy().astype(np.float32))
            variant_embeddings.append(np.concatenate(outputs, axis=0))
        fused = np.mean(np.stack(variant_embeddings, axis=0), axis=0)
        return _normalize_rows(fused)


class RepoLocalMatchingEngine:
    def __init__(self, cfg: StandaloneHybridConfig):
        self.cfg = cfg
        self.device = _resolve_device(cfg.runtime.device)
        self.local_cfg = _local_config(cfg)
        self.wt_channels = (
            build_wildlife_tools_channels(self.local_cfg, device=self.device)
            if self.local_cfg.wildlife_tools_channels
            else {}
        )
        self.kornia_channels = (
            build_kornia_channels(self.local_cfg, device=self.device)
            if self.local_cfg.kornia_channels
            else {}
        )

    def compute_dense_scores(
        self,
        *,
        meta_df: pd.DataFrame,
        root: str,
        candidate_pairs: np.ndarray,
        pre_transform: Any | None,
        cache_root: str | Path,
        stage: str,
    ) -> dict[str, np.ndarray]:
        if not bool(self.cfg.local.enabled):
            return {}
        if candidate_pairs.size == 0:
            return {}
        return run_local_matching(
            ds_name=self.cfg.data.dataset,
            stage=stage,
            score_mode=self.local_cfg.match_score_mode,
            wt_channels=self.wt_channels,
            kornia_channels=self.kornia_channels,
            meta_df=meta_df,
            root=root,
            pairs=[(int(i), int(j)) for i, j in candidate_pairs.tolist()],
            pre_transform=pre_transform,
            row_transform=None,
            salamander_spot_cfg=self.local_cfg.salamander_spot,
            runtime_device=self.device,
            local_resize_long_edge=self.local_cfg.local_resize_long_edge,
            cache_root=cache_root,
        )


def build_pair_score_matrix(
    *,
    candidate_pairs: np.ndarray,
    embeddings: dict[str, np.ndarray],
    local_dense_scores: dict[str, np.ndarray],
    arcface_embeddings: np.ndarray | None,
    expected_channel_names: Sequence[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    dynamic_channels: list[str] = []
    if "megadesc" in embeddings:
        dynamic_channels.append("cosine_megadesc")
    if "miew" in embeddings:
        dynamic_channels.append("cosine_miew")
    if arcface_embeddings is not None:
        dynamic_channels.append("cosine_arcface")
    dynamic_channels.extend(sorted(local_dense_scores.keys()))

    channel_names = list(expected_channel_names or dynamic_channels)
    index_pairs = [(int(i), int(j)) for i, j in candidate_pairs.tolist()]
    scores = np.zeros((len(index_pairs), len(channel_names)), dtype=np.float32)

    local_channel_set = set(local_dense_scores.keys())
    for row_idx, (i, j) in enumerate(index_pairs):
        for col_idx, channel_name in enumerate(channel_names):
            if channel_name == "cosine_megadesc":
                scores[row_idx, col_idx] = float(embeddings["megadesc"][i] @ embeddings["megadesc"][j])
            elif channel_name == "cosine_miew":
                scores[row_idx, col_idx] = float(embeddings["miew"][i] @ embeddings["miew"][j])
            elif channel_name == "cosine_arcface":
                if arcface_embeddings is not None:
                    scores[row_idx, col_idx] = float(arcface_embeddings[i] @ arcface_embeddings[j])
            elif channel_name in local_channel_set:
                value = float(local_dense_scores[channel_name][i, j])
                if not np.isfinite(value):
                    value = 0.0
                scores[row_idx, col_idx] = value
    return scores, channel_names


def _safe_binary_metric(
    y_true: np.ndarray,
    scores: np.ndarray,
    metric_fn: Any,
) -> float | None:
    if np.unique(y_true).size < 2 or np.unique(scores).size < 2:
        return None
    try:
        return float(metric_fn(y_true, scores))
    except Exception:
        return None


def summarize_channel_diagnostics(
    *,
    raw_scores: np.ndarray,
    calibrated_scores: np.ndarray,
    pair_labels: np.ndarray,
    channel_names: Sequence[str],
) -> dict[str, dict[str, float | None]]:
    y = np.asarray(pair_labels, dtype=np.int32)
    pos_mask = y == 1
    neg_mask = y == 0

    def _summary(values: np.ndarray) -> dict[str, float | None]:
        arr = np.asarray(values, dtype=np.float32)
        return {
            "mean": float(arr.mean()) if arr.size else None,
            "std": float(arr.std()) if arr.size else None,
            "min": float(arr.min()) if arr.size else None,
            "max": float(arr.max()) if arr.size else None,
        }

    out: dict[str, dict[str, float | None]] = {}
    for idx, name in enumerate(channel_names):
        raw = np.asarray(raw_scores[:, idx], dtype=np.float32)
        calibrated = np.asarray(calibrated_scores[:, idx], dtype=np.float32)
        raw_pos = raw[pos_mask]
        raw_neg = raw[neg_mask]
        cal_pos = calibrated[pos_mask]
        cal_neg = calibrated[neg_mask]
        out[str(name)] = {
            "raw_auc": _safe_binary_metric(y, raw, roc_auc_score),
            "raw_ap": _safe_binary_metric(y, raw, average_precision_score),
            "raw_mean_pos": float(raw_pos.mean()) if raw_pos.size else None,
            "raw_mean_neg": float(raw_neg.mean()) if raw_neg.size else None,
            "raw_gap_pos_minus_neg": float(raw_pos.mean() - raw_neg.mean()) if raw_pos.size and raw_neg.size else None,
            "calibrated_auc": _safe_binary_metric(y, calibrated, roc_auc_score),
            "calibrated_ap": _safe_binary_metric(y, calibrated, average_precision_score),
            "calibrated_mean_pos": float(cal_pos.mean()) if cal_pos.size else None,
            "calibrated_mean_neg": float(cal_neg.mean()) if cal_neg.size else None,
            "calibrated_gap_pos_minus_neg": (
                float(cal_pos.mean() - cal_neg.mean()) if cal_pos.size and cal_neg.size else None
            ),
            "raw": _summary(raw),
            "calibrated": _summary(calibrated),
        }
    return out


class StandaloneHybridPipeline:
    def __init__(self, cfg: StandaloneHybridConfig):
        self.cfg = cfg
        self.pre_cfg = _preprocessing_config(cfg)
        self.pre_transform = build_dataset_pre_transform(
            self.pre_cfg,
            cfg.data.dataset,
            runtime_device=_resolve_device(cfg.runtime.device),
        )
        self.global_embedder = GlobalEmbedder(cfg)
        self.local_engine = RepoLocalMatchingEngine(cfg)
        self.arcface_trainer = ArcFaceTrainer(cfg)
        self.calibrator = SafeIsotonicCalibrator()
        self.fusion_optimizer = PowellFusionOptimizer(cfg.clustering.linkage)
        self.xgb = XGBoostPairwiseClassifier(cfg.fusion.xgboost)
        self.channel_names: list[str] = []
        self.weights: dict[str, float] = {}
        self.threshold: float = 0.5
        self.arcface_training_history: list[dict[str, float]] = []

    def fit(
        self,
        *,
        train_df: pd.DataFrame,
        root: str,
        cache_root: str | Path,
    ) -> dict[str, Any]:
        train_images = load_preprocessed_images(
            meta_df=train_df,
            root=root,
            pre_transform=self.pre_transform,
            desc="SAM3 preprocessing (fit)",
        )
        labels = train_df["identity"].astype("category").cat.codes.to_numpy()

        embeddings = self.global_embedder.extract(train_images)

        arcface_embeddings = None
        if bool(self.cfg.arcface.enabled):
            _, self.arcface_training_history = self.arcface_trainer.fit(train_images, labels)
            arcface_embeddings = self.arcface_trainer.extract(train_images)

        candidate_pairs, candidate_stats = select_candidates(
            embeddings=embeddings,
            arcface_embeddings=arcface_embeddings,
            cfg=self.cfg.candidates,
        )
        candidate_stats["true_pair_stats"] = summarize_shortlist_true_pairs(
            labels=labels,
            candidate_pairs=candidate_pairs,
        )

        local_dense = self.local_engine.compute_dense_scores(
            meta_df=train_df,
            root=root,
            candidate_pairs=candidate_pairs,
            pre_transform=self.pre_transform,
            cache_root=cache_root,
            stage="fit",
        )
        pair_scores, self.channel_names = build_pair_score_matrix(
            candidate_pairs=candidate_pairs,
            embeddings=embeddings,
            local_dense_scores=local_dense,
            arcface_embeddings=arcface_embeddings,
        )

        pair_labels = np.asarray(
            [1.0 if labels[i] == labels[j] else 0.0 for i, j in candidate_pairs.tolist()],
            dtype=np.float32,
        )
        if bool(self.cfg.calibration.enabled):
            self.calibrator.fit(pair_scores, pair_labels)
            calibrated = self.calibrator.transform(pair_scores)
        else:
            calibrated = pair_scores

        channel_diagnostics = summarize_channel_diagnostics(
            raw_scores=pair_scores,
            calibrated_scores=calibrated,
            pair_labels=pair_labels,
            channel_names=self.channel_names,
        )

        if bool(self.cfg.fusion.optimize_weights):
            self.weights, self.threshold, objective_ari = self.fusion_optimizer.optimize(
                calibrated_scores=calibrated,
                candidate_pairs=candidate_pairs,
                n_images=len(train_df),
                labels=labels,
                channel_names=self.channel_names,
            )
        else:
            weight = 1.0 / max(1, len(self.channel_names))
            self.weights = {name: weight for name in self.channel_names}
            self.threshold = 0.5
            objective_ari = float("nan")

        fused_scores = calibrated @ np.asarray([self.weights[name] for name in self.channel_names], dtype=np.float32)
        xgb_used = False
        if self.xgb.enabled and len(candidate_pairs) > 0:
            nn_overlaps = self.xgb.compute_nn_overlaps(
                embeddings=embeddings,
                candidate_pairs=candidate_pairs,
            )
            xgb_features = self.xgb.build_features(
                embeddings=embeddings,
                candidate_pairs=candidate_pairs,
                fused_scores=fused_scores,
                nn_overlaps=nn_overlaps,
                arcface_embeddings=arcface_embeddings,
            )
            xgb_used = self.xgb.train(xgb_features, pair_labels)

        return {
            "candidate_stats": candidate_stats,
            "channel_names": list(self.channel_names),
            "channel_diagnostics": channel_diagnostics,
            "weights": dict(self.weights),
            "threshold": float(self.threshold),
            "optimizer_objective_ari": float(objective_ari) if np.isfinite(objective_ari) else None,
            "arcface_enabled": bool(self.cfg.arcface.enabled),
            "arcface_used": arcface_embeddings is not None,
            "arcface_training_history": list(self.arcface_training_history),
            "xgboost_enabled": bool(self.cfg.fusion.xgboost.enabled),
            "xgboost_used": bool(xgb_used),
        }

    def predict(
        self,
        *,
        eval_df: pd.DataFrame,
        root: str,
        cache_root: str | Path,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        eval_images = load_preprocessed_images(
            meta_df=eval_df,
            root=root,
            pre_transform=self.pre_transform,
            desc="SAM3 preprocessing (predict)",
        )
        labels = eval_df["identity"].astype("category").cat.codes.to_numpy()
        embeddings = self.global_embedder.extract(eval_images)
        arcface_embeddings = self.arcface_trainer.extract(eval_images)

        candidate_pairs, candidate_stats = select_candidates(
            embeddings=embeddings,
            arcface_embeddings=arcface_embeddings,
            cfg=self.cfg.candidates,
        )
        candidate_stats["true_pair_stats"] = summarize_shortlist_true_pairs(
            labels=labels,
            candidate_pairs=candidate_pairs,
        )
        local_dense = self.local_engine.compute_dense_scores(
            meta_df=eval_df,
            root=root,
            candidate_pairs=candidate_pairs,
            pre_transform=self.pre_transform,
            cache_root=cache_root,
            stage="predict",
        )
        pair_scores, _ = build_pair_score_matrix(
            candidate_pairs=candidate_pairs,
            embeddings=embeddings,
            local_dense_scores=local_dense,
            arcface_embeddings=arcface_embeddings,
            expected_channel_names=self.channel_names,
        )
        calibrated = self.calibrator.transform(pair_scores) if bool(self.cfg.calibration.enabled) else pair_scores
        fused_scores = calibrated @ np.asarray([self.weights[name] for name in self.channel_names], dtype=np.float32)

        final_scores = fused_scores
        xgb_used = False
        if self.xgb.model is not None and len(candidate_pairs) > 0:
            nn_overlaps = self.xgb.compute_nn_overlaps(
                embeddings=embeddings,
                candidate_pairs=candidate_pairs,
            )
            xgb_features = self.xgb.build_features(
                embeddings=embeddings,
                candidate_pairs=candidate_pairs,
                fused_scores=fused_scores,
                nn_overlaps=nn_overlaps,
                arcface_embeddings=arcface_embeddings,
            )
            xgb_probs = self.xgb.predict(xgb_features)
            alpha = float(self.cfg.fusion.xgboost.blend_alpha)
            final_scores = alpha * xgb_probs + (1.0 - alpha) * fused_scores
            xgb_used = True

        pred_labels = cluster_from_sparse_scores(
            n_images=len(eval_df),
            candidate_pairs=candidate_pairs,
            pair_scores=final_scores,
            threshold=self.threshold,
            linkage=self.cfg.clustering.linkage,
        )
        metrics = _repo_metric_payload(clustering_metrics(labels, pred_labels))
        diagnostics = {
            "candidate_stats": candidate_stats,
            "xgboost_used": bool(xgb_used),
            "threshold": float(self.threshold),
            "channel_names": list(self.channel_names),
            "weights": dict(self.weights),
            "val": metrics,
        }
        return pred_labels, diagnostics


def _parse_folds(value: str | None, default_folds: Sequence[int], n_splits: int) -> list[int]:
    if value is None or not str(value).strip():
        folds = [int(x) for x in default_folds]
    else:
        text = str(value).strip().lower()
        if text == "all":
            folds = list(range(int(n_splits)))
        else:
            folds = [int(chunk.strip()) for chunk in value.split(",") if chunk.strip()]
    for fold in folds:
        if fold < 0 or fold >= int(n_splits):
            raise ValueError(f"Fold {fold} is out of range [0, {int(n_splits) - 1}]")
    return folds


def run_fold(
    *,
    cfg: StandaloneHybridConfig,
    dataset_root: str,
    bundle: Any,
    fold_index: int,
    fold_out: Path,
) -> dict[str, Any]:
    train_df = bundle.train_df.dropna(subset=["identity"]).copy().reset_index(drop=True)
    split = build_identity_grouped_kfold_split(
        labeled_df=train_df,
        n_splits=int(cfg.data.cv_n_splits),
        fold_index=int(fold_index),
        seed=int(cfg.experiment.seed),
        group_col="identity",
    )
    train_dev_df = split.train_dev_df.reset_index(drop=True)
    val_df = split.val_df.reset_index(drop=True)

    LOGGER.info(
        "Fold %s: train_dev=%s images / %s IDs, val=%s images / %s IDs",
        fold_index,
        len(train_dev_df),
        train_dev_df["identity"].nunique(),
        len(val_df),
        val_df["identity"].nunique(),
    )

    pipeline = StandaloneHybridPipeline(cfg)
    fit_diag = pipeline.fit(
        train_df=train_dev_df,
        root=dataset_root,
        cache_root=fold_out / "cache" / "fit",
    )
    pred_labels, pred_diag = pipeline.predict(
        eval_df=val_df,
        root=dataset_root,
        cache_root=fold_out / "cache" / "predict",
    )

    predictions = pd.DataFrame(
        {
            "image_id": val_df["image_id"].astype(str),
            "identity": val_df["identity"].astype(str),
            "pred_cluster": pred_labels.astype(int),
        }
    )
    predictions.to_csv(fold_out / "predictions.csv", index=False)

    summary = {
        cfg.data.dataset: {
            "fit": fit_diag,
            "val": pred_diag["val"],
            "diagnostics": {
                "candidate_stats_fit": fit_diag["candidate_stats"],
                "candidate_stats_val": pred_diag["candidate_stats"],
                "channel_names": fit_diag["channel_names"],
                "weights": fit_diag["weights"],
                "threshold": fit_diag["threshold"],
                "arcface_used": fit_diag["arcface_used"],
                "xgboost_used": pred_diag["xgboost_used"],
                "n_train_dev_images": int(len(train_dev_df)),
                "n_train_dev_ids": int(train_dev_df["identity"].nunique()),
                "n_val_images": int(len(val_df)),
                "n_val_ids": int(val_df["identity"].nunique()),
            },
        }
    }
    fit_shortlist_stats = dict(fit_diag["candidate_stats"].get("true_pair_stats", {}))
    val_shortlist_stats = dict(pred_diag["candidate_stats"].get("true_pair_stats", {}))
    write_json(fold_out / "summary.json", summary)
    write_json(
        fold_out / "metrics.json",
        {
            "fold_index": int(fold_index),
            "dataset": cfg.data.dataset,
            "val": pred_diag["val"],
            "fit": fit_diag,
            "diagnostics": {
                "candidate_stats_fit": fit_diag["candidate_stats"],
                "candidate_stats_val": pred_diag["candidate_stats"],
            },
        },
    )
    return {
        "fold_index": int(fold_index),
        "output_dir": str(fold_out),
        "diagnostics": summary,
        "val_metrics": pred_diag["val"],
        "fit_shortlist_stats": fit_shortlist_stats,
        "val_shortlist_stats": val_shortlist_stats,
    }


def build_cv_report(
    *,
    cfg: StandaloneHybridConfig,
    fold_results: list[dict[str, Any]],
    out_root: Path,
) -> dict[str, Any]:
    metric_keys = sorted(
        {
            key
            for fold in fold_results
            for key in fold["val_metrics"].keys()
        }
    )
    dataset_summary: dict[str, Any] = {"n_folds_with_data": len(fold_results)}
    for key in metric_keys:
        values = [float(fold["val_metrics"][key]) for fold in fold_results if key in fold["val_metrics"]]
        if values:
            dataset_summary[key] = _aggregate_metric(values)
    dataset_summary["per_fold"] = [
        {"fold_index": int(fold["fold_index"]), **{k: float(v) for k, v in fold["val_metrics"].items()}}
        for fold in fold_results
    ]
    dataset_summary["shortlist_true_pair_stats"] = {
        "fit": _aggregate_numeric_dicts(
            [
                fold["fit_shortlist_stats"]
                for fold in fold_results
                if isinstance(fold.get("fit_shortlist_stats"), Mapping)
            ]
        ),
        "val": _aggregate_numeric_dicts(
            [
                fold["val_shortlist_stats"]
                for fold in fold_results
                if isinstance(fold.get("val_shortlist_stats"), Mapping)
            ]
        ),
        "per_fold": [
            {
                "fold_index": int(fold["fold_index"]),
                "fit": dict(fold.get("fit_shortlist_stats", {})),
                "val": dict(fold.get("val_shortlist_stats", {})),
            }
            for fold in fold_results
        ],
    }

    return {
        "folds": [int(fold["fold_index"]) for fold in fold_results],
        "n_splits": int(cfg.data.cv_n_splits),
        "output_dir": str(out_root),
        "per_dataset": {cfg.data.dataset: dataset_summary},
        "overall": {
            f"macro_{key}": value
            for key, value in dataset_summary.items()
            if isinstance(value, dict) and "mean" in value
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Standalone Salamander hybrid ArcFace experiment with SAM3 square-pad preprocessing."
    )
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--folds", default=None, help="Comma-separated fold list or 'all'")
    parser.add_argument("--output-dir", default=None, help="Optional output directory override")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.output_dir:
        cfg.output.output_dir = str(Path(args.output_dir).expanduser())
    out_root = ensure_dir(cfg.output.output_dir)
    set_seed(int(cfg.experiment.seed))
    LOGGER.info(
        "Runtime worker budget: cpu_threads=%s pair_num_workers=%s",
        _cpu_thread_budget(),
        _loader_num_workers(int(cfg.local.pair_num_workers)),
    )

    status = ExperimentStatusWriter(
        output_dir=out_root,
        experiment_name=str(cfg.experiment.name),
        config_path=str(Path(args.config).expanduser()),
    )
    selected_dataset = [cfg.data.dataset]
    status.write_started(
        planned_datasets=selected_dataset,
        datasets_total=len(_parse_folds(args.folds, cfg.data.folds, cfg.data.cv_n_splits)),
        message="Standalone hybrid ArcFace experiment started.",
        source="experiment",
    )

    try:
        folds = _parse_folds(args.folds, cfg.data.folds, cfg.data.cv_n_splits)
        LOGGER.info("Running folds: %s", folds)

        dataset_obj, metadata, _ = load_competition_metadata(cfg.data.root_dir)
        bundles = {bundle.name: bundle for bundle in list_dataset_bundles(metadata)}
        if cfg.data.dataset not in bundles:
            raise ValueError(f"Dataset {cfg.data.dataset!r} not found in metadata bundles.")
        bundle = bundles[cfg.data.dataset]

        fold_results: list[dict[str, Any]] = []
        for idx, fold_index in enumerate(folds, start=1):
            status.write_progress(
                phase="fold",
                current_dataset=cfg.data.dataset,
                dataset_stage=f"fold_{fold_index}",
                datasets_completed=idx - 1,
                datasets_total=len(folds),
                selected_datasets=selected_dataset,
                message=f"Running fold {fold_index}.",
                source="experiment",
            )
            fold_out = ensure_dir(out_root / f"fold_{fold_index}")
            fold_result = run_fold(
                cfg=cfg,
                dataset_root=str(dataset_obj.root),
                bundle=bundle,
                fold_index=fold_index,
                fold_out=fold_out,
            )
            fold_results.append(fold_result)

        report = build_cv_report(cfg=cfg, fold_results=fold_results, out_root=out_root)
        summary_path = out_root / "summary.json"
        cv_summary_path = out_root / "cv_summary.json"
        write_json(summary_path, report)
        write_json(cv_summary_path, report)

        status.write_final(
            state="succeeded",
            phase="complete",
            datasets_completed=len(folds),
            datasets_total=len(folds),
            current_dataset=cfg.data.dataset,
            selected_datasets=selected_dataset,
            summary_path=summary_path,
            submission_path=None,
            registry_path=None,
            partial_submission=False,
            message="Standalone hybrid ArcFace experiment completed successfully.",
            source="experiment",
        )
        status.write_review_bundle(
            state="succeeded",
            selected_datasets=selected_dataset,
            summary_path=summary_path,
            submission_path=None,
            registry_path=None,
            partial_submission=False,
            expect_summary=True,
            expect_submission=False,
            expect_registry=False,
        )
        status.touch_done(success=True)
    except Exception as exc:
        error = {"type": exc.__class__.__name__, "message": str(exc)}
        status.write_final(
            state="failed",
            phase="failed",
            current_dataset=cfg.data.dataset,
            selected_datasets=selected_dataset,
            summary_path=out_root / "summary.json" if (out_root / "summary.json").exists() else None,
            submission_path=None,
            registry_path=None,
            partial_submission=False,
            error=error,
            message="Standalone hybrid ArcFace experiment failed.",
            source="experiment",
        )
        status.write_review_bundle(
            state="failed",
            selected_datasets=selected_dataset,
            summary_path=out_root / "summary.json" if (out_root / "summary.json").exists() else None,
            submission_path=None,
            registry_path=None,
            partial_submission=False,
            error=error,
            expect_summary=False,
            expect_submission=False,
            expect_registry=False,
        )
        status.touch_done(success=False)
        raise


if __name__ == "__main__":
    main()
