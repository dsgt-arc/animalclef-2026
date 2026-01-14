"""
Quick run examples (from repo root):
- k-NN baseline (paper defaults: k=1, mu=0.5, isotonic):
  python users/evan/inference.py knn \
    --data-root /projects/esmit61/animalclef-2026/data \
    --extractor megadescriptor-l-384 --similarity cosine --calibration isotonic \
    --k 1 --train-ratio 0.8 --val-ratio-of-test 0.5 --seed 0

- WildFusion (global+locals, shortlist B=300, paper-ish defaults):
  python users/evan/inference.py fusion \
    --data-root /projects/esmit61/animalclef-2026/data \
    --priority megadescriptor-l-384 \
    --calibrated megadescriptor-l-384,superpoint-lightglue,disk-lightglue,aliked-lightglue,sift-lightglue,loftr \
    --calibration isotonic --k 1 --budget 300 --mu 0.5 \
    --train-ratio 0.8 --val-ratio-of-test 0.5 --seed 0

- Smaller MegaDescriptor variants (GPU constrained):
  python users/evan/inference.py knn \
    --data-root /scratch/animalclef-2026/sharks \
    --extractor megadescriptor-t-224 --similarity cosine --calibration isotonic \
    --k 1 --train-ratio 0.8 --val-ratio-of-test 0.5 --seed 0

- DINOv3 models (requires timm >= 1.0.20):
  # Small (fastest)
  python users/evan/inference.py knn \
    --data-root /projects/esmit61/animalclef-2026/data \
    --extractor dinov3-vits16 --similarity cosine --calibration isotonic \
    --k 1 --train-ratio 0.8 --val-ratio-of-test 0.5 --seed 0 --num-workers 3

  # Base (balanced speed/quality)
  python users/evan/inference.py knn \
    --data-root /scratch/animalclef-2026/sharks \
    --extractor dinov3-vitb16 --similarity cosine --calibration isotonic \
    --k 1 --train-ratio 0.8 --val-ratio-of-test 0.5 --seed 0

  # Huge+ (high quality, GPU intensive)
  python users/evan/inference.py knn \
    --data-root /scratch/animalclef-2026/sharks \
    --extractor dinov3-h+ --similarity cosine --calibration isotonic \
    --k 1 --train-ratio 0.8 --val-ratio-of-test 0.5 --seed 0

  # 7B (very slow, batch_size=1, requires lots of VRAM)
  python users/evan/inference.py knn \
    --data-root /projects/esmit61/animalclef-2026/data \
    --extractor dinov3-7b --similarity cosine --calibration isotonic \
    --k 1 --train-ratio 0.8 --val-ratio-of-test 0.5 --seed 0

- WildFusion with DINOv3 as priority model:
  python users/evan/inference.py fusion \
    --data-root /scratch/animalclef-2026/sharks \
    --priority dinov3-vitb16 \
    --calibrated dinov3-vitb16,superpoint-lightglue,disk-lightglue,aliked-lightglue,sift-lightglue,loftr \
    --calibration isotonic --k 1 --budget 300 --mu 0.5 \
    --train-ratio 0.8 --val-ratio-of-test 0.5 --seed 0

- Tune µ for locals, then reuse in fusion:
  python users/evan/inference.py tune-mu \
    --data-root /scratch/animalclef-2026/sharks \
    --pipelines superpoint-lightglue,disk-lightglue,aliked-lightglue,sift-lightglue,loftr \
    --mu-grid 0.2,0.4,0.5,0.6,0.8 \
    --train-ratio 0.8 --val-ratio-of-test 0.5 --seed 0
  python users/evan/inference.py fusion \
    --data-root /scratch/animalclef-2026/sharks \
    --priority megadescriptor-l-384 \
    --calibrated megadescriptor-l-384,superpoint-lightglue,disk-lightglue,aliked-lightglue,sift-lightglue,loftr \
    --calibration isotonic --k 1 --budget 300 --mu 0.5 \
    --tuned-mu /scratch/animalclef-2026/sharks/processed/tuning/mu_grid_train0.8_val0.5_seed0.json \
    --train-ratio 0.8 --val-ratio-of-test 0.5 --seed 0

- Summarize results:
  python users/evan/inference.py summarize \
    --data-root /scratch/animalclef-2026/sharks --pipeline all --sort-by accuracy
"""
import inspect
import json
import os
import pickle
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import luigi
import numpy as np
import pandas as pd
import timm
import torch
import torchvision.transforms as T
import typer
from wildlife_datasets import datasets, splits
from wildlife_tools.data import ImageDataset
from wildlife_tools.features import (
    AlikedExtractor,
    DeepFeatures,
    DiskExtractor,
    SiftExtractor,
    SuperPointExtractor,
)
from wildlife_tools.inference import KnnClassifier
from wildlife_tools.similarity import (
    CosineSimilarity,
    MatchLightGlue,
    MatchLOFTR,
    SimilarityPipeline,
    WildFusion,
)
from wildlife_tools.similarity.pairwise.collectors import CollectCounts
from wildlife_tools.similarity.calibration import (
    IsotonicCalibration,
    LogisticCalibration,
    reliability_diagram,
)

app = typer.Typer(help="WildFusion / WildlifeDatasets ReID Pipeline (paper-aligned)")


# -----------------------------------------------------------------------------
# Paper-aligned preprocessing presets
# -----------------------------------------------------------------------------

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# CLIP mean/std (OpenAI CLIP)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

MEGA_MEAN = (0.5, 0.5, 0.5)
MEGA_STD = (0.5, 0.5, 0.5)

# Smaller MegaDescriptor variants for GPU-constrained machines
MEGADESC_MODELS: Dict[str, Dict[str, object]] = {
    # Large
    "megadescriptor-l-384": {
        "hf_id": "hf-hub:BVRA/MegaDescriptor-L-384",
        "img": 384,
        "mean": MEGA_MEAN,
        "std": MEGA_STD,
        "batch": 256,
    },
    "megadescriptor-l-224": {
        "hf_id": "hf-hub:BVRA/MegaDescriptor-L-224",
        "img": 224,
        "mean": MEGA_MEAN,
        "std": MEGA_STD,
        "batch": 512,
    },
    # Medium-ish
    "megadescriptor-b-224": {
        "hf_id": "hf-hub:BVRA/MegaDescriptor-B-224",
        "img": 224,
        "mean": MEGA_MEAN,
        "std": MEGA_STD,
        "batch": 512,
    },
    "megadescriptor-s-224": {
        "hf_id": "hf-hub:BVRA/MegaDescriptor-S-224",
        "img": 224,
        "mean": MEGA_MEAN,
        "std": MEGA_STD,
        "batch": 512,
    },
    "megadescriptor-t-224": {
        "hf_id": "hf-hub:BVRA/MegaDescriptor-T-224",
        "img": 224,
        "mean": MEGA_MEAN,
        "std": MEGA_STD,
        "batch": 512,
    },
}

MEGADESC_ALIASES = {
    "megadescriptor-l": "megadescriptor-l-384",
    "megadescriptor-t": "megadescriptor-t-224",
    "megadescriptor-s": "megadescriptor-s-224",
    "megadescriptor-b": "megadescriptor-b-224",
}

# DINOv3 models (requires timm >= 1.0.20)
# Model cards: https://huggingface.co/timm/vit_*_dinov3.lvd1689m
DINOV3_MODELS: Dict[str, Dict[str, object]] = {
    "dinov3-vits16": {
        "timm_name": "vit_small_patch16_dinov3.lvd1689m",
        "batch": 512,
    },
    "dinov3-vitb16": {
        "timm_name": "vit_base_patch16_dinov3.lvd1689m",
        "batch": 256,
    },
    "dinov3-vith16plus": {
        "timm_name": "vit_huge_plus_patch16_dinov3.lvd1689m",
        "batch": 16,
    },
    "dinov3-vit7b16": {
        "timm_name": "vit_7b_patch16_dinov3.lvd1689m",
        "batch": 1,
    },
}

DINOV3_ALIASES = {
    "dinov3-small": "dinov3-vits16",
    "dinov3-s": "dinov3-vits16",
    "dinov3-b": "dinov3-vitb16",
    "dinov3-base": "dinov3-vitb16",
    "dinov3-h+": "dinov3-vith16plus",
    "dinov3-hplus": "dinov3-vith16plus",
    "dinov3-huge": "dinov3-vith16plus",
    "dinov3-7b": "dinov3-vit7b16",
}


# -----------------------------------------------------------------------------
# Timing utilities (research/experiments)
# -----------------------------------------------------------------------------

def _cuda_sync_if_available(enabled: bool) -> None:
    """Synchronize CUDA to make wall-clock timings reflect async GPU work."""
    if enabled and torch.cuda.is_available():
        torch.cuda.synchronize()


class TimingRecorder:
    """
    Lightweight timing recorder for research runs.
    Uses perf_counter wall time; optionally CUDA-syncs around blocks for GPU correctness.
    """

    def __init__(self, sync_cuda: Optional[bool] = None):
        self.sync_cuda = torch.cuda.is_available() if sync_cuda is None else bool(sync_cuda)
        self.meta: Dict[str, object] = {}
        self.timings: List[Dict[str, object]] = []

    @contextmanager
    def block(self, name: str):
        rec: Dict[str, object] = {"name": name}
        _cuda_sync_if_available(self.sync_cuda)
        t0 = time.perf_counter()
        c0 = time.process_time()
        try:
            yield rec
        finally:
            _cuda_sync_if_available(self.sync_cuda)
            rec["wall_s"] = float(time.perf_counter() - t0)
            rec["cpu_s"] = float(time.process_time() - c0)
            self.timings.append(rec)

    def total_wall_s(self) -> float:
        for r in self.timings:
            if r.get("name") == "total" and isinstance(r.get("wall_s"), (float, int)):
                return float(r["wall_s"])
        return float(sum(float(r.get("wall_s") or 0.0) for r in self.timings))

    def as_dict(self) -> Dict[str, object]:
        return {
            "meta": self.meta,
            "timings": self.timings,
            "total_wall_s": self.total_wall_s(),
        }


def _timing_json_path_for_output(output_path: str) -> str:
    p = Path(output_path)
    if p.suffix:
        return str(p.with_name(p.stem + "_timing.json"))
    return str(p.with_name(p.name + "_timing.json"))


def _write_timing_json(output_path: str, payload: Dict[str, object]) -> str:
    timing_path = _timing_json_path_for_output(output_path)
    Path(timing_path).parent.mkdir(parents=True, exist_ok=True)
    with open(timing_path, "w") as f:
        json.dump(payload, f, indent=2)
    return timing_path


def _canonical_extractor(name: str) -> str:
    """Canonicalize extractor names (aliases, case)."""
    name = (name or "").strip()
    key = name.lower()
    # Apply MegaDescriptor aliases first
    key = MEGADESC_ALIASES.get(key, key)
    # Then apply DINOv3 aliases
    key = DINOV3_ALIASES.get(key, key)
    return key


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _megadescriptor_transform(img_size: int) -> T.Compose:
    # Paper/model-card aligned normalization for MegaDescriptor.
    return T.Compose(
        [
            T.Resize(size=(img_size, img_size)),
            T.ToTensor(),
            T.Normalize(mean=MEGA_MEAN, std=MEGA_STD),
        ]
    )


def _simple_transform(img_size: int, mean: Tuple[float, float, float], std: Tuple[float, float, float]) -> T.Compose:
    return T.Compose(
        [
            T.Resize(size=(img_size, img_size)),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ]
    )


def _timm_eval_transform(model: torch.nn.Module):
    """
    Return timm-recommended eval transforms (resize/normalize) for a created model.
    Uses timm.data.resolve_model_data_config + timm.data.create_transform per official model cards.
    """
    data_config = timm.data.resolve_model_data_config(model)
    transform = timm.data.create_transform(**data_config, is_training=False)
    return transform


# -----------------------------------------------------------------------------
# Luigi tasks
# -----------------------------------------------------------------------------

class BaseTask(luigi.Task):
    """Base task with configurable raw and processed data paths."""

    data_root = luigi.Parameter(default="~/scratch/ai4animals/visual_eda")

    @property
    def raw_path(self):
        return str(Path(self.data_root).expanduser())

    @property
    def processed_path(self):
        return str(Path(self.data_root).expanduser() / "processed")

    def output_path(self, subfolder, *filenames):
        output_dir = Path(self.processed_path) / subfolder
        output_dir.mkdir(parents=True, exist_ok=True)
        return luigi.LocalTarget(output_dir / Path(*filenames))


class DownloadData(BaseTask):
    """Downloads the WhaleSharkID dataset and saves the metadata object."""

    def run(self):
        data_dir = Path(self.raw_path) / "whalesharkid"
        data_dir.mkdir(parents=True, exist_ok=True)
        marker = data_dir / "already_downloaded"

        # Only download if not already present
        if not marker.exists():
            datasets.WhaleSharkID.get_data(root=str(data_dir))
            marker.write_text("ok\n")

        metadata = datasets.WhaleSharkID(root=str(data_dir))

        with open(self.output().path, "wb") as f:
            pickle.dump(metadata, f)

    def output(self):
        return self.output_path("metadata", "whalesharkid.pkl")


class SplitData(BaseTask):
    """
    Paper-aligned split protocol:
    1) Closed-set train/test with ratio ~0.8/0.2 (identities appear in both).
    2) Split the held-out test set into val/test with ratio 0.5/0.5.
    """

    train_ratio = luigi.FloatParameter(default=0.8)
    val_ratio_of_test = luigi.FloatParameter(default=0.5)
    seed = luigi.IntParameter(default=0)

    def requires(self):
        return DownloadData(data_root=self.data_root)

    def run(self):
        np.random.seed(self.seed)

        with open(self.input().path, "rb") as f:
            metadata = pickle.load(f)
        df = metadata.df

        # Split 1: closed-set train vs. test
        splitter1 = splits.ClosedSetSplit(ratio_train=self.train_ratio)
        idx_train, idx_test_full = splitter1.split(df)[0]

        # Split 2: test -> val / test
        df_test_full = df.loc[idx_test_full]
        splitter2 = splits.ClosedSetSplit(ratio_train=self.val_ratio_of_test)
        idx_val, idx_test = splitter2.split(df_test_full)[0]

        splits_data = {"idx_train": idx_train, "idx_val": idx_val, "idx_test": idx_test}

        with open(self.output().path, "wb") as f:
            pickle.dump(splits_data, f)

    def output(self):
        return self.output_path(
            "splits",
            f"closed_train{self.train_ratio}_val{self.val_ratio_of_test}_seed{self.seed}.pkl",
        )


class ExtractFeatures(BaseTask):
    """
    (Basic Pipeline) Extracts features for train, validation, and test sets.
    """

    extractor_name = luigi.Parameter(default="megadescriptor-l-384")
    train_ratio = luigi.FloatParameter(default=0.8)
    val_ratio_of_test = luigi.FloatParameter(default=0.5)
    split_seed = luigi.IntParameter(default=0)
    max_identities = luigi.IntParameter(default=None)
    max_images_per_identity = luigi.IntParameter(default=None)
    num_workers = luigi.IntParameter(default=32)

    def requires(self):
        return {
            "data": DownloadData(data_root=self.data_root),
            "splits": SplitData(
                data_root=self.data_root,
                train_ratio=self.train_ratio,
                val_ratio_of_test=self.val_ratio_of_test,
                seed=self.split_seed,
            ),
        }

    def get_extractor_and_transform(self):
        device = _device()
        name = _canonical_extractor(self.extractor_name)

        # --- MegaDescriptor family (paper-aligned preprocessing) ---
        if name in MEGADESC_MODELS:
            cfg = MEGADESC_MODELS[name]
            model = timm.create_model(str(cfg["hf_id"]), num_classes=0, pretrained=True)
            extractor = DeepFeatures(
                model,
                device=device,
                num_workers=self.num_workers,
                batch_size=int(cfg["batch"]),
            )
            transform = _megadescriptor_transform(int(cfg["img"]))
            return extractor, transform

        # --- DINOv3 (requires timm >= 1.0.20) ---
        if name in DINOV3_MODELS:
            cfg = DINOV3_MODELS[name]
            model = timm.create_model(
                str(cfg["timm_name"]),
                num_classes=0,
                pretrained=True,
            )
            extractor = DeepFeatures(
                model,
                device=device,
                num_workers=self.num_workers,
                batch_size=int(cfg["batch"]),
            )
            transform = _timm_eval_transform(model)
            return extractor, transform

        # --- DINOv2 ---
        if name == "dinov2-vits14":
            model = timm.create_model(
                "hf-hub:timm/vit_small_patch14_dinov2.lvd142m",
                num_classes=0,
                pretrained=True,
            )
            extractor = DeepFeatures(model, device=device, num_workers=self.num_workers, batch_size=512)
            transform = _simple_transform(512, IMAGENET_MEAN, IMAGENET_STD)
            return extractor, transform

        if name == "dinov2-vitb14":
            model = timm.create_model(
                "hf-hub:timm/vit_base_patch14_dinov2.lvd142m",
                num_classes=0,
                pretrained=True,
            )
            extractor = DeepFeatures(model, device=device, num_workers=self.num_workers, batch_size=256)
            transform = _simple_transform(512, IMAGENET_MEAN, IMAGENET_STD)
            return extractor, transform

        if name == "dinov2-vitl14":
            model = timm.create_model(
                "hf-hub:timm/vit_large_patch14_dinov2.lvd142m",
                num_classes=0,
                pretrained=True,
            )
            extractor = DeepFeatures(model, device=device, num_workers=self.num_workers, batch_size=128)
            transform = _simple_transform(512, IMAGENET_MEAN, IMAGENET_STD)
            return extractor, transform

        # --- CLIP ---
        if name == "clip-vit-b-32":
            model = timm.create_model(
                "hf-hub:timm/vit_base_patch32_clip_224.openai",
                num_classes=0,
                pretrained=True,
            )
            extractor = DeepFeatures(model, device=device, num_workers=self.num_workers, batch_size=512)
            # IMPORTANT: CLIP normalization != ImageNet
            transform = _simple_transform(224, CLIP_MEAN, CLIP_STD)
            return extractor, transform

        # --- Local extractors ---
        if name == "superpoint":
            extractor = SuperPointExtractor(
                device=device,
                num_workers=self.num_workers,
                max_num_keypoints=512,
                force_num_keypoints=True,
                detection_threshold=0.0,
            )
            transform = T.Compose([T.Resize(size=(512, 512)), T.ToTensor()])
            return extractor, transform

        if name == "disk":
            extractor = DiskExtractor(
                device=device,
                num_workers=self.num_workers,
                max_num_keypoints=512,
                force_num_keypoints=True,
                detection_threshold=0.0,
            )
            transform = T.Compose([T.Resize(size=(512, 512)), T.ToTensor()])
            return extractor, transform

        if name == "aliked":
            extractor = AlikedExtractor(
                device=device,
                num_workers=self.num_workers,
                max_num_keypoints=512,
                force_num_keypoints=True,
                detection_threshold=0.0,
            )
            transform = T.Compose([T.Resize(size=(512, 512)), T.ToTensor()])
            return extractor, transform

        if name == "sift":
            extractor = SiftExtractor(
                max_num_keypoints=512,
                force_num_keypoints=True,
                detection_threshold=0.0,
            )
            transform = T.Compose([T.Resize(size=(512, 512)), T.ToTensor()])
            return extractor, transform

        raise ValueError(f"Unknown extractor_name: {self.extractor_name} (canonical: {name})")

    def run(self):
        timing = TimingRecorder()
        timing.meta = {
            "task": "ExtractFeatures",
            "data_root": str(self.data_root),
            "extractor": _canonical_extractor(self.extractor_name),
            "device": _device(),
            "num_workers": int(self.num_workers),
            "train_ratio": float(self.train_ratio),
            "val_ratio_of_test": float(self.val_ratio_of_test),
            "split_seed": int(self.split_seed),
            "max_identities": None if self.max_identities is None else int(self.max_identities),
            "max_images_per_identity": None
            if self.max_images_per_identity is None
            else int(self.max_images_per_identity),
            "sync_cuda": bool(timing.sync_cuda),
            "started_at_unix": float(time.time()),
        }

        with timing.block("total"):
            with open(self.input()["data"].path, "rb") as f:
                metadata = pickle.load(f)
            with open(self.input()["splits"].path, "rb") as f:
                splits_idx = pickle.load(f)

            df_train = metadata.df.loc[splits_idx["idx_train"]]
            df_val = metadata.df.loc[splits_idx["idx_val"]]
            df_test = metadata.df.loc[splits_idx["idx_test"]]

            if self.max_identities is not None:
                top_identities = (
                    df_train[metadata.col_label]
                    .value_counts()
                    .head(self.max_identities)
                    .index.tolist()
                )
                df_train = df_train[df_train[metadata.col_label].isin(top_identities)]
                df_val = df_val[df_val[metadata.col_label].isin(top_identities)]
                df_test = df_test[df_test[metadata.col_label].isin(top_identities)]

            if self.max_images_per_identity is not None:
                df_train = df_train.groupby(metadata.col_label).head(self.max_images_per_identity)
                df_val = df_val.groupby(metadata.col_label).head(self.max_images_per_identity)
                df_test = df_test.groupby(metadata.col_label).head(self.max_images_per_identity)

            timing.meta.update(
                {
                    "n_train": int(len(df_train)),
                    "n_val": int(len(df_val)),
                    "n_test": int(len(df_test)),
                    "n_train_identities": int(df_train[metadata.col_label].nunique()),
                }
            )

            with timing.block("build_extractor_and_transform"):
                extractor, transform = self.get_extractor_and_transform()

            datasets_out = {}
            features_out = {}
            for split, df in [("train", df_train), ("val", df_val), ("test", df_test)]:
                with timing.block(f"extract_features_{split}") as rec:
                    rec["n_images"] = int(len(df))
                    rec["n_identities"] = int(df[metadata.col_label].nunique())
                    dataset = ImageDataset(df, metadata.root, transform=transform)
                    datasets_out[f"labels_{split}"] = dataset.labels_string
                    features_out[f"features_{split}"] = extractor(dataset)

            with open(self.output().path, "wb") as f:
                pickle.dump({**datasets_out, **features_out}, f)

        timing.meta["ended_at_unix"] = float(time.time())
        timing.meta["output_path"] = self.output().path
        timing_path = _write_timing_json(self.output().path, timing.as_dict())
        print(f"[Timing] wrote {timing_path}")

    def output(self):
        split_suffix = f"_tr{self.train_ratio}_val{self.val_ratio_of_test}_seed{self.split_seed}"
        suffix = split_suffix
        if self.max_identities is not None:
            suffix += f"_maxid{self.max_identities}"
        if self.max_images_per_identity is not None:
            suffix += f"_maximg{self.max_images_per_identity}"
        return self.output_path("features", f"{_canonical_extractor(self.extractor_name)}{suffix}.pkl")


class CalculateSimilarity(BaseTask):
    """(Basic Pipeline) Calculates similarity matrices."""

    similarity_name = luigi.Parameter(default="cosine")
    extractor_name = luigi.Parameter(default="megadescriptor-l-384")
    train_ratio = luigi.FloatParameter(default=0.8)
    val_ratio_of_test = luigi.FloatParameter(default=0.5)
    split_seed = luigi.IntParameter(default=0)
    mu = luigi.FloatParameter(default=0.5)
    max_identities = luigi.IntParameter(default=None)
    max_images_per_identity = luigi.IntParameter(default=None)
    num_workers = luigi.IntParameter(default=32)

    def requires(self):
        return ExtractFeatures(
            data_root=self.data_root,
            extractor_name=self.extractor_name,
            train_ratio=self.train_ratio,
            val_ratio_of_test=self.val_ratio_of_test,
            split_seed=self.split_seed,
            max_identities=self.max_identities,
            max_images_per_identity=self.max_images_per_identity,
            num_workers=self.num_workers,
        )

    def run(self):
        timing = TimingRecorder()
        timing.meta = {
            "task": "CalculateSimilarity",
            "data_root": str(self.data_root),
            "extractor": _canonical_extractor(self.extractor_name),
            "similarity": str(self.similarity_name),
            "mu": float(self.mu),
            "device": _device(),
            "num_workers": int(self.num_workers),
            "train_ratio": float(self.train_ratio),
            "val_ratio_of_test": float(self.val_ratio_of_test),
            "split_seed": int(self.split_seed),
            "max_identities": None if self.max_identities is None else int(self.max_identities),
            "max_images_per_identity": None
            if self.max_images_per_identity is None
            else int(self.max_images_per_identity),
            "sync_cuda": bool(timing.sync_cuda),
            "started_at_unix": float(time.time()),
        }

        with timing.block("total"):
            with open(self.input().path, "rb") as f:
                features = pickle.load(f)

            if "labels_train" in features:
                timing.meta.update(
                    {
                        "n_train": int(len(features["labels_train"])),
                        "n_val": int(len(features["labels_val"])),
                        "n_test": int(len(features["labels_test"])),
                    }
                )

            if self.similarity_name == "cosine":
                sim_func = CosineSimilarity()
                with timing.block("sim_val_train"):
                    cal_sim = sim_func(features["features_val"], features["features_train"])
                with timing.block("sim_test_train"):
                    eval_sim = sim_func(features["features_test"], features["features_train"])
            elif self.similarity_name == "lightglue":
                device = _device()
                # extractor_name must be local feature type: superpoint/disk/aliked/sift
                local_name = _canonical_extractor(self.extractor_name)
                timing.meta.update({"local_features": local_name, "device": device})

                with timing.block("init_matcher"):
                    matcher = MatchLightGlue(
                        features=local_name,
                        device=device,
                        batch_size=256,
                        init_threshold=0.0,
                        collector=CollectCounts(thresholds=(self.mu,)),
                    )

                def _extract_counts(sim_matrix):
                    if isinstance(sim_matrix, dict):
                        if self.mu in sim_matrix:
                            return sim_matrix[self.mu]
                        for key in sim_matrix:
                            if str(key) == str(self.mu):
                                return sim_matrix[key]
                        return list(sim_matrix.values())[0]
                    return sim_matrix

                with timing.block("match_val_train"):
                    cal_sim_raw = matcher(features["features_val"], features["features_train"])
                with timing.block("match_test_train"):
                    eval_sim_raw = matcher(features["features_test"], features["features_train"])

                cal_sim = _extract_counts(cal_sim_raw)
                eval_sim = _extract_counts(eval_sim_raw)
            else:
                raise ValueError(f"Unknown similarity_name: {self.similarity_name}")

            with open(self.output().path, "wb") as f:
                pickle.dump({"cal_sim": cal_sim, "eval_sim": eval_sim}, f)

        timing.meta["ended_at_unix"] = float(time.time())
        timing.meta["output_path"] = self.output().path
        timing_path = _write_timing_json(self.output().path, timing.as_dict())
        print(f"[Timing] wrote {timing_path}")

    def output(self):
        split_suffix = f"_tr{self.train_ratio}_val{self.val_ratio_of_test}_seed{self.split_seed}"
        suffix = split_suffix
        if self.max_identities is not None:
            suffix += f"_maxid{self.max_identities}"
        if self.max_images_per_identity is not None:
            suffix += f"_maximg{self.max_images_per_identity}"
        if self.similarity_name == "lightglue":
            suffix += f"_mu{self.mu}"
        return self.output_path(
            "similarity",
            f"ext-{_canonical_extractor(self.extractor_name)}_sim-{self.similarity_name}{suffix}.pkl",
        )


class EvaluateModel(BaseTask):
    """(Basic Pipeline) Runs k-NN classification with optional calibration."""

    k = luigi.IntParameter(default=1)
    calibration_name = luigi.Parameter(default="none")
    similarity_name = luigi.Parameter(default="cosine")
    extractor_name = luigi.Parameter(default="megadescriptor-l-384")
    train_ratio = luigi.FloatParameter(default=0.8)
    val_ratio_of_test = luigi.FloatParameter(default=0.5)
    split_seed = luigi.IntParameter(default=0)
    mu = luigi.FloatParameter(default=0.5)
    max_identities = luigi.IntParameter(default=None)
    max_images_per_identity = luigi.IntParameter(default=None)
    num_workers = luigi.IntParameter(default=32)

    def _validate_combination(self):
        global_extractors = [
            # MegaDescriptor family
            "megadescriptor-l-384",
            "megadescriptor-l-224",
            "megadescriptor-b-224",
            "megadescriptor-s-224",
            "megadescriptor-t-224",
            # Aliases
            "megadescriptor-l",
            "megadescriptor-b",
            "megadescriptor-s",
            "megadescriptor-t",
            # DINOv2
            "dinov2-vits14",
            "dinov2-vitb14",
            "dinov2-vitl14",
            # DINOv3
            "dinov3-vits16",
            "dinov3-vitb16",
            "dinov3-vith16plus",
            "dinov3-vit7b16",
            # DINOv3 aliases
            "dinov3-small",
            "dinov3-s",
            "dinov3-b",
            "dinov3-base",
            "dinov3-h+",
            "dinov3-hplus",
            "dinov3-huge",
            "dinov3-7b",
            # CLIP
            "clip-vit-b-32",
        ]
        local_extractors = ["superpoint", "disk", "aliked", "sift"]

        global_similarities = ["cosine"]
        local_similarities = ["lightglue"]

        e = _canonical_extractor(self.extractor_name)
        s = (self.similarity_name or "").strip().lower()

        is_global_extractor = e in [x.lower() for x in global_extractors]
        is_local_extractor = e in local_extractors
        is_global_similarity = s in global_similarities
        is_local_similarity = s in local_similarities

        if is_global_extractor and is_local_similarity:
            raise ValueError(
                f"Invalid combination: {self.extractor_name} (global) cannot be used with "
                f"{self.similarity_name} (local)."
            )
        if is_local_extractor and is_global_similarity:
            raise ValueError(
                f"Invalid combination: {self.extractor_name} (local) cannot be used with "
                f"{self.similarity_name} (global)."
            )

    def requires(self):
        self._validate_combination()
        return {
            "features": ExtractFeatures(
                data_root=self.data_root,
                extractor_name=self.extractor_name,
                train_ratio=self.train_ratio,
                val_ratio_of_test=self.val_ratio_of_test,
                split_seed=self.split_seed,
                max_identities=self.max_identities,
                max_images_per_identity=self.max_images_per_identity,
                num_workers=self.num_workers,
            ),
            "similarity": CalculateSimilarity(
                data_root=self.data_root,
                extractor_name=self.extractor_name,
                similarity_name=self.similarity_name,
                train_ratio=self.train_ratio,
                val_ratio_of_test=self.val_ratio_of_test,
                split_seed=self.split_seed,
                mu=self.mu,
                max_identities=self.max_identities,
                max_images_per_identity=self.max_images_per_identity,
                num_workers=self.num_workers,
            ),
        }

    def run(self):
        timing = TimingRecorder()
        timing.meta = {
            "task": "EvaluateModel",
            "data_root": str(self.data_root),
            "extractor": _canonical_extractor(self.extractor_name),
            "similarity": str(self.similarity_name),
            "calibration": str(self.calibration_name),
            "k": int(self.k),
            "mu": float(self.mu),
            "device": _device(),
            "num_workers": int(self.num_workers),
            "train_ratio": float(self.train_ratio),
            "val_ratio_of_test": float(self.val_ratio_of_test),
            "split_seed": int(self.split_seed),
            "max_identities": None if self.max_identities is None else int(self.max_identities),
            "max_images_per_identity": None
            if self.max_images_per_identity is None
            else int(self.max_images_per_identity),
            "sync_cuda": bool(timing.sync_cuda),
            "started_at_unix": float(time.time()),
        }

        with timing.block("total"):
            with open(self.input()["features"].path, "rb") as f:
                features = pickle.load(f)
            with open(self.input()["similarity"].path, "rb") as f:
                similarity = pickle.load(f)

            timing.meta.update(
                {
                    "n_train": int(len(features["labels_train"])),
                    "n_val": int(len(features["labels_val"])),
                    "n_test": int(len(features["labels_test"])),
                }
            )

            eval_sim = similarity["eval_sim"]
            cal_sim = similarity["cal_sim"]

            if self.calibration_name != "none":
                with timing.block("calibration_fit_predict"):
                    if self.calibration_name == "isotonic":
                        calibrator = IsotonicCalibration()
                    elif self.calibration_name == "logistic":
                        calibrator = LogisticCalibration()
                    else:
                        raise ValueError(f"Unknown calibration_name: {self.calibration_name}")

                    hits = features["labels_val"][:, None] == features["labels_train"][None, :]
                    calibrator.fit(cal_sim.flatten(), hits.flatten())
                    eval_sim = calibrator.predict(eval_sim)

            with timing.block("knn_predict"):
                classifier = KnnClassifier(k=self.k, database_labels=features["labels_train"])
                predictions = classifier(eval_sim)
                accuracy = np.mean(features["labels_test"] == predictions)

            with timing.block("ece"):
                hits_test = features["labels_test"][:, None] == features["labels_train"][None, :]
                ece = reliability_diagram(eval_sim.flatten(), hits_test.flatten(), skip_plot=True)

            results = {
            "extractor": _canonical_extractor(self.extractor_name),
            "similarity": self.similarity_name,
            "calibration": self.calibration_name,
            "k": int(self.k),
            "train_ratio": float(self.train_ratio),
            "val_ratio_of_test": float(self.val_ratio_of_test),
            "split_seed": int(self.split_seed),
            "mu": float(self.mu),
            "accuracy": float(accuracy),
            "ece": float(ece),
        }

            with self.output().open("w") as f:
                json.dump(results, f, indent=2)

        timing.meta["ended_at_unix"] = float(time.time())
        timing.meta["output_path"] = self.output().path
        timing_path = _write_timing_json(self.output().path, timing.as_dict())
        print(f"[Timing] wrote {timing_path}")

    def output(self):
        split_suffix = f"_tr{self.train_ratio}_val{self.val_ratio_of_test}_seed{self.split_seed}"
        suffix = split_suffix
        if self.max_identities is not None:
            suffix += f"_maxid{self.max_identities}"
        if self.max_images_per_identity is not None:
            suffix += f"_maximg{self.max_images_per_identity}"
        if self.similarity_name == "lightglue":
            suffix += f"_mu{self.mu}"
        filename = (
            f"ext-{_canonical_extractor(self.extractor_name)}_sim-{self.similarity_name}"
            f"_cal-{self.calibration_name}_k-{self.k}{suffix}.json"
        )
        return self.output_path("results_knn", filename)


class EvaluateWildFusion(BaseTask):
    """(Complex Pipeline) Runs the full WildFusion pipeline."""

    k = luigi.IntParameter(default=1)
    B = luigi.IntParameter(default=300)
    priority_extractor = luigi.Parameter(default="megadescriptor-l-384")
    calibrated_extractors = luigi.ListParameter(
        default=[
            "megadescriptor-l-384",
            "superpoint-lightglue",
            "disk-lightglue",
            "aliked-lightglue",
            "sift-lightglue",
            "loftr",
        ]
    )
    calibration_name = luigi.Parameter(default="isotonic")
    train_ratio = luigi.FloatParameter(default=0.8)
    val_ratio_of_test = luigi.FloatParameter(default=0.5)
    split_seed = luigi.IntParameter(default=0)
    max_identities = luigi.IntParameter(default=None)
    max_images_per_identity = luigi.IntParameter(default=None)
    mu = luigi.FloatParameter(default=0.5)
    tuned_mu_path = luigi.Parameter(default=None)
    num_workers = luigi.IntParameter(default=32)

    def requires(self):
        return {
            "data": DownloadData(data_root=self.data_root),
            "splits": SplitData(
                data_root=self.data_root,
                train_ratio=self.train_ratio,
                val_ratio_of_test=self.val_ratio_of_test,
                seed=self.split_seed,
            ),
        }

    @staticmethod
    def build_pipeline(extractor_name, calibration_obj, mu=0.5, device=None, num_workers=32):
        """Factory for SimilarityPipeline objects used by WildFusion."""
        device = device or _device()
        name = _canonical_extractor(extractor_name)
        thresholds = (mu,) if isinstance(mu, (float, int)) else tuple(mu)

        # --- Global pipelines ---
        if name in MEGADESC_MODELS:
            cfg = MEGADESC_MODELS[name]
            model = timm.create_model(str(cfg["hf_id"]), num_classes=0, pretrained=True)
            extractor = DeepFeatures(model, device=device, num_workers=num_workers, batch_size=int(cfg["batch"]))
            transform = _megadescriptor_transform(int(cfg["img"]))
            matcher = CosineSimilarity()
            return SimilarityPipeline(matcher=matcher, extractor=extractor, calibration=calibration_obj, transform=transform)

        # --- DINOv3 (requires timm >= 1.0.20) ---
        if name in DINOV3_MODELS:
            cfg = DINOV3_MODELS[name]
            model = timm.create_model(
                str(cfg["timm_name"]),
                num_classes=0,
                pretrained=True,
            )
            extractor = DeepFeatures(
                model,
                device=device,
                num_workers=num_workers,
                batch_size=int(cfg["batch"]),
            )
            transform = _timm_eval_transform(model)
            matcher = CosineSimilarity()
            return SimilarityPipeline(matcher=matcher, extractor=extractor, calibration=calibration_obj, transform=transform)

        if name == "dinov2-vits14":
            model = timm.create_model(
                "hf-hub:timm/vit_small_patch14_dinov2.lvd142m", num_classes=0, pretrained=True
            )
            extractor = DeepFeatures(model, device=device, num_workers=num_workers, batch_size=512)
            transform = _simple_transform(512, IMAGENET_MEAN, IMAGENET_STD)
            matcher = CosineSimilarity()
            return SimilarityPipeline(matcher=matcher, extractor=extractor, calibration=calibration_obj, transform=transform)

        if name == "dinov2-vitb14":
            model = timm.create_model(
                "hf-hub:timm/vit_base_patch14_dinov2.lvd142m", num_classes=0, pretrained=True
            )
            extractor = DeepFeatures(model, device=device, num_workers=num_workers, batch_size=256)
            transform = _simple_transform(512, IMAGENET_MEAN, IMAGENET_STD)
            matcher = CosineSimilarity()
            return SimilarityPipeline(matcher=matcher, extractor=extractor, calibration=calibration_obj, transform=transform)

        if name == "dinov2-vitl14":
            model = timm.create_model(
                "hf-hub:timm/vit_large_patch14_dinov2.lvd142m", num_classes=0, pretrained=True
            )
            extractor = DeepFeatures(model, device=device, num_workers=num_workers, batch_size=128)
            transform = _simple_transform(512, IMAGENET_MEAN, IMAGENET_STD)
            matcher = CosineSimilarity()
            return SimilarityPipeline(matcher=matcher, extractor=extractor, calibration=calibration_obj, transform=transform)

        if name == "clip-vit-b-32":
            model = timm.create_model(
                "hf-hub:timm/vit_base_patch32_clip_224.openai", num_classes=0, pretrained=True
            )
            extractor = DeepFeatures(model, device=device, num_workers=num_workers, batch_size=512)
            transform = _simple_transform(224, CLIP_MEAN, CLIP_STD)
            matcher = CosineSimilarity()
            return SimilarityPipeline(matcher=matcher, extractor=extractor, calibration=calibration_obj, transform=transform)

        # --- Local pipelines ---
        if name == "superpoint-lightglue":
            extractor = SuperPointExtractor(
                device=device, num_workers=num_workers, max_num_keypoints=512, force_num_keypoints=True, detection_threshold=0.0
            )
            transform = T.Compose([T.Resize(size=(512, 512)), T.ToTensor()])
            matcher = MatchLightGlue(
                features="superpoint",
                device=device,
                batch_size=256,
                init_threshold=0.0,
                collector=CollectCounts(thresholds=thresholds),
            )
            return SimilarityPipeline(matcher=matcher, extractor=extractor, calibration=calibration_obj, transform=transform)

        if name == "sift-lightglue":
            extractor = SiftExtractor(max_num_keypoints=512, force_num_keypoints=True, detection_threshold=0.0)
            transform = T.Compose([T.Resize(size=(512, 512)), T.ToTensor()])
            matcher = MatchLightGlue(
                features="sift",
                device=device,
                batch_size=256,
                init_threshold=0.0,
                collector=CollectCounts(thresholds=thresholds),
            )
            return SimilarityPipeline(matcher=matcher, extractor=extractor, calibration=calibration_obj, transform=transform)

        if name == "aliked-lightglue":
            extractor = AlikedExtractor(
                device=device, num_workers=num_workers, max_num_keypoints=512, force_num_keypoints=True, detection_threshold=0.0
            )
            transform = T.Compose([T.Resize(size=(512, 512)), T.ToTensor()])
            matcher = MatchLightGlue(
                features="aliked",
                device=device,
                batch_size=256,
                init_threshold=0.0,
                collector=CollectCounts(thresholds=thresholds),
            )
            return SimilarityPipeline(matcher=matcher, extractor=extractor, calibration=calibration_obj, transform=transform)

        if name == "disk-lightglue":
            extractor = DiskExtractor(
                device=device, num_workers=num_workers, max_num_keypoints=512, force_num_keypoints=True, detection_threshold=0.0
            )
            transform = T.Compose([T.Resize(size=(512, 512)), T.ToTensor()])
            matcher = MatchLightGlue(
                features="disk",
                device=device,
                batch_size=256,
                init_threshold=0.0,
                collector=CollectCounts(thresholds=thresholds),
            )
            return SimilarityPipeline(matcher=matcher, extractor=extractor, calibration=calibration_obj, transform=transform)

        if name == "loftr":
            extractor = None
            transform = T.Compose([T.Resize(size=(512, 512)), T.Grayscale(), T.ToTensor()])
            matcher = MatchLOFTR(
                pretrained="outdoor",
                device=device,
                init_threshold=0.0,
                collector=CollectCounts(thresholds=thresholds),
            )
            return SimilarityPipeline(matcher=matcher, extractor=extractor, calibration=calibration_obj, transform=transform)

        raise ValueError(f"Unknown pipeline extractor_name: {extractor_name} (canonical: {name})")

    @staticmethod
    def _make_wildfusion(calibrated_pipelines_list, priority_pipeline):
        """
        Compatibility helper: wildlife-tools has used different argument names over versions.
        Supports both:
          - WildFusion(calibrated_matchers=..., priority_matcher=...)
          - WildFusion(calibrated_pipelines=..., priority_pipeline=...)
        """
        sig = inspect.signature(WildFusion.__init__)
        params = set(sig.parameters.keys())

        kwargs = {}
        if "calibrated_matchers" in params:
            kwargs["calibrated_matchers"] = calibrated_pipelines_list
        elif "calibrated_pipelines" in params:
            kwargs["calibrated_pipelines"] = calibrated_pipelines_list
        else:
            # best-effort fallback (positional)
            return WildFusion(calibrated_pipelines_list)

        if priority_pipeline is not None:
            if "priority_matcher" in params:
                kwargs["priority_matcher"] = priority_pipeline
            elif "priority_pipeline" in params:
                kwargs["priority_pipeline"] = priority_pipeline
            # else: no priority arg supported in this version

        return WildFusion(**kwargs)

    def run(self):
        B_value = None if not self.B or self.B <= 0 else int(self.B)
        timing = TimingRecorder()
        timing.meta = {
            "task": "EvaluateWildFusion",
            "data_root": str(self.data_root),
            "priority_extractor": _canonical_extractor(self.priority_extractor),
            "calibrated_extractors": list(self.calibrated_extractors),
            "calibration": str(self.calibration_name),
            "k": int(self.k),
            "B": B_value,
            "mu_default": float(self.mu),
            "tuned_mu_path": None if self.tuned_mu_path is None else str(self.tuned_mu_path),
            "device": _device(),
            "num_workers": int(self.num_workers),
            "train_ratio": float(self.train_ratio),
            "val_ratio_of_test": float(self.val_ratio_of_test),
            "split_seed": int(self.split_seed),
            "max_identities": None if self.max_identities is None else int(self.max_identities),
            "max_images_per_identity": None
            if self.max_images_per_identity is None
            else int(self.max_images_per_identity),
            "sync_cuda": bool(timing.sync_cuda),
            "started_at_unix": float(time.time()),
        }

        with timing.block("total"):
            mu_map: Dict[str, float] = {}
            if self.tuned_mu_path:
                with timing.block("load_tuned_mu"):
                    try:
                        with open(Path(self.tuned_mu_path).expanduser()) as f:
                            raw_map = json.load(f)
                        for name, value in raw_map.items():
                            if isinstance(value, dict) and "best_mu" in value:
                                mu_map[name] = float(value["best_mu"])
                            else:
                                try:
                                    mu_map[name] = float(value)
                                except (TypeError, ValueError):
                                    continue
                    except FileNotFoundError:
                        print(f"[TuneMu] File not found at {self.tuned_mu_path}; using default mu={self.mu}")

            timing.meta["mu_map"] = mu_map

            with timing.block("load_metadata_and_splits"):
                with open(self.input()["data"].path, "rb") as f:
                    metadata = pickle.load(f)
                with open(self.input()["splits"].path, "rb") as f:
                    splits_idx = pickle.load(f)

            device = _device()
            timing.meta["device"] = device

            def make_calibrator():
                if self.calibration_name == "isotonic":
                    return IsotonicCalibration()
                if self.calibration_name == "logistic":
                    return LogisticCalibration()
                if self.calibration_name == "none":
                    return None
                raise ValueError(f"Unknown calibration_name: {self.calibration_name}")

            # Priority (shortlist) pipeline: usually uncalibrated for ranking
            with timing.block("build_priority_pipeline"):
                priority_pipeline = self.build_pipeline(
                    self.priority_extractor,
                    calibration_obj=None,
                    mu=mu_map.get(self.priority_extractor, self.mu),
                    device=device,
                    num_workers=self.num_workers,
                )

            calibrated_pipelines_list = []
            calibrated_names = []
            for extractor_name in self.calibrated_extractors:
                mu_value = mu_map.get(extractor_name, self.mu)
                with timing.block(f"build_calibrated_pipeline_{_canonical_extractor(extractor_name)}") as rec:
                    rec["mu"] = float(mu_value)
                    calibrated_names.append(extractor_name)
                    calibrated_pipelines_list.append(
                        self.build_pipeline(
                            extractor_name,
                            calibration_obj=make_calibrator() if self.calibration_name != "none" else None,
                            mu=mu_value,
                            device=device,
                            num_workers=self.num_workers,
                        )
                    )

            # Ensure priority extractor is also part of calibrated fusion set unless already included
            if self.priority_extractor not in self.calibrated_extractors:
                mu_value = mu_map.get(self.priority_extractor, self.mu)
                with timing.block(f"build_calibrated_pipeline_{_canonical_extractor(self.priority_extractor)}") as rec:
                    rec["mu"] = float(mu_value)
                    calibrated_names.append(self.priority_extractor)
                    calibrated_pipelines_list.append(
                        self.build_pipeline(
                            self.priority_extractor,
                            calibration_obj=make_calibrator() if self.calibration_name != "none" else None,
                            mu=mu_value,
                            device=device,
                            num_workers=self.num_workers,
                        )
                    )

            # Datasets
            df_train = metadata.df.loc[splits_idx["idx_train"]]
            df_val = metadata.df.loc[splits_idx["idx_val"]]
            df_test = metadata.df.loc[splits_idx["idx_test"]]

            if self.max_identities is not None:
                top_identities = (
                    df_train[metadata.col_label].value_counts().head(self.max_identities).index.tolist()
                )
                df_train = df_train[df_train[metadata.col_label].isin(top_identities)]
                df_val = df_val[df_val[metadata.col_label].isin(top_identities)]
                df_test = df_test[df_test[metadata.col_label].isin(top_identities)]

            if self.max_images_per_identity is not None:
                df_train = df_train.groupby(metadata.col_label).head(self.max_images_per_identity)
                df_val = df_val.groupby(metadata.col_label).head(self.max_images_per_identity)
                df_test = df_test.groupby(metadata.col_label).head(self.max_images_per_identity)

            timing.meta.update(
                {
                    "n_train": int(len(df_train)),
                    "n_val": int(len(df_val)),
                    "n_test": int(len(df_test)),
                    "n_train_identities": int(df_train[metadata.col_label].nunique()),
                }
            )

            with timing.block("build_datasets"):
                dataset_train = ImageDataset(df_train, metadata.root)
                dataset_val = ImageDataset(df_val, metadata.root)
                dataset_test = ImageDataset(df_test, metadata.root)

            # Instantiate WildFusion (compat across wildlife-tools versions)
            with timing.block("init_wildfusion"):
                wildfusion = self._make_wildfusion(calibrated_pipelines_list, priority_pipeline)

            # Fit calibration models (paper step)
            if self.calibration_name != "none":
                print(f"Fitting {self.calibration_name} calibration models on val/train...")
                with timing.block("fit_calibration"):
                    wildfusion.fit_calibration(dataset_val, dataset_train)

            # Inference with shortlist budget B
            print(f"Running WildFusion inference with B={B_value}...")

            # Compat for call signature (B vs budget)
            call_sig = inspect.signature(wildfusion.__call__)
            call_params = set(call_sig.parameters.keys())
            call_kwargs = {}
            if B_value is not None:
                if "B" in call_params:
                    call_kwargs["B"] = B_value
                elif "budget" in call_params:
                    call_kwargs["budget"] = B_value
                # else: just call without shortlist param

            with timing.block("wildfusion_inference") as infer_rec:
                similarity = wildfusion(dataset_test, dataset_train, **call_kwargs)
                if isinstance(similarity, dict):
                    similarity_matrix = list(similarity.values())[0]
                else:
                    similarity_matrix = similarity
                infer_rec["B"] = B_value

            n_queries = int(len(dataset_test))
            if n_queries > 0 and isinstance(infer_rec.get("wall_s"), (float, int)):
                timing.meta["ms_per_query"] = float(1000.0 * float(infer_rec["wall_s"]) / n_queries)

            with timing.block("knn_predict"):
                classifier = KnnClassifier(k=self.k, database_labels=dataset_train.labels_string)
                predictions = classifier(similarity_matrix)
                accuracy = np.mean(dataset_test.labels_string == predictions)

            with timing.block("ece"):
                hits = dataset_test.labels_string[:, None] == dataset_train.labels_string[None, :]
                ece = reliability_diagram(
                    similarity_matrix.astype(np.float32).flatten(),
                    hits.flatten(),
                    skip_plot=True,
                )

            results = {
                "priority_extractor": _canonical_extractor(self.priority_extractor),
                "calibrated_extractors": calibrated_names,
                "calibration": self.calibration_name,
                "k": int(self.k),
                "B": B_value,
                "train_ratio": float(self.train_ratio),
                "val_ratio_of_test": float(self.val_ratio_of_test),
                "split_seed": int(self.split_seed),
                "mu_default": float(self.mu),
                "mu_map": mu_map,
                "accuracy": float(accuracy),
                "ece": float(ece),
            }

            with self.output().open("w") as f:
                json.dump(results, f, indent=2)

        timing.meta["ended_at_unix"] = float(time.time())
        timing.meta["output_path"] = self.output().path
        timing_path = _write_timing_json(self.output().path, timing.as_dict())
        print(f"[Timing] wrote {timing_path}")

    def output(self):
        priority_short = (
            _canonical_extractor(self.priority_extractor)
            .replace("megadescriptor-l-384", "megaL384")
            .replace("megadescriptor-l-224", "megaL224")
            .replace("megadescriptor-b-224", "megaB224")
            .replace("megadescriptor-s-224", "megaS224")
            .replace("megadescriptor-t-224", "megaT224")
        )
        calibrated_short = "_".join([c.replace("superpoint-lightglue", "sp-lg") for c in self.calibrated_extractors])
        split_suffix = f"_tr{self.train_ratio}_val{self.val_ratio_of_test}_seed{self.split_seed}"
        filename = f"p-{priority_short}_c-{calibrated_short}_cal-{self.calibration_name}_k-{self.k}_B-{self.B}{split_suffix}.json"
        return self.output_path("results_wildfusion", filename)


class TuneMu(BaseTask):
    """
    Grid-search µ thresholds for local matchers (and LoFTR) on val vs. train.
    Uses CollectCounts with multiple thresholds in a single pass.
    """

    mu_candidates = luigi.ListParameter(default=[0.2, 0.4, 0.5, 0.6, 0.8])
    pipelines_to_tune = luigi.ListParameter(
        default=[
            "superpoint-lightglue",
            "disk-lightglue",
            "aliked-lightglue",
            "sift-lightglue",
            "loftr",
        ]
    )
    train_ratio = luigi.FloatParameter(default=0.8)
    val_ratio_of_test = luigi.FloatParameter(default=0.5)
    split_seed = luigi.IntParameter(default=0)
    max_identities = luigi.IntParameter(default=None)
    max_images_per_identity = luigi.IntParameter(default=None)
    k = luigi.IntParameter(default=1)
    num_workers = luigi.IntParameter(default=32)

    def requires(self):
        return {
            "data": DownloadData(data_root=self.data_root),
            "splits": SplitData(
                data_root=self.data_root,
                train_ratio=self.train_ratio,
                val_ratio_of_test=self.val_ratio_of_test,
                seed=self.split_seed,
            ),
        }

    def run(self):
        mu_grid = [float(x) for x in self.mu_candidates]
        device = _device()
        timing = TimingRecorder()
        timing.meta = {
            "task": "TuneMu",
            "data_root": str(self.data_root),
            "pipelines": list(self.pipelines_to_tune),
            "mu_grid": mu_grid,
            "k": int(self.k),
            "device": device,
            "num_workers": int(self.num_workers),
            "train_ratio": float(self.train_ratio),
            "val_ratio_of_test": float(self.val_ratio_of_test),
            "split_seed": int(self.split_seed),
            "max_identities": None if self.max_identities is None else int(self.max_identities),
            "max_images_per_identity": None
            if self.max_images_per_identity is None
            else int(self.max_images_per_identity),
            "sync_cuda": bool(timing.sync_cuda),
            "started_at_unix": float(time.time()),
        }

        with timing.block("total"):
            with timing.block("load_metadata_and_splits"):
                with open(self.input()["data"].path, "rb") as f:
                    metadata = pickle.load(f)
                with open(self.input()["splits"].path, "rb") as f:
                    splits_idx = pickle.load(f)

            df_train = metadata.df.loc[splits_idx["idx_train"]]
            df_val = metadata.df.loc[splits_idx["idx_val"]]

            if self.max_identities is not None:
                top_identities = (
                    df_train[metadata.col_label].value_counts().head(self.max_identities).index.tolist()
                )
                df_train = df_train[df_train[metadata.col_label].isin(top_identities)]
                df_val = df_val[df_val[metadata.col_label].isin(top_identities)]

            if self.max_images_per_identity is not None:
                df_train = df_train.groupby(metadata.col_label).head(self.max_images_per_identity)
                df_val = df_val.groupby(metadata.col_label).head(self.max_images_per_identity)

            timing.meta.update(
                {
                    "n_train": int(len(df_train)),
                    "n_val": int(len(df_val)),
                    "n_train_identities": int(df_train[metadata.col_label].nunique()),
                }
            )

            with timing.block("build_datasets"):
                dataset_train = ImageDataset(df_train, metadata.root)
                dataset_val = ImageDataset(df_val, metadata.root)

            results = {}
            classifier = KnnClassifier(k=self.k, database_labels=dataset_train.labels_string)

            def _pick_score(thresh_map, mu_value):
                if mu_value in thresh_map:
                    return thresh_map[mu_value]
                for key in thresh_map:
                    if str(key) == str(mu_value):
                        return thresh_map[key]
                return list(thresh_map.values())[0]

            for pipeline_name in self.pipelines_to_tune:
                with timing.block(f"build_pipeline_{pipeline_name}"):
                    pipeline = EvaluateWildFusion.build_pipeline(
                        pipeline_name,
                        calibration_obj=None,
                        mu=tuple(mu_grid),
                        device=device,
                        num_workers=self.num_workers,
                    )

                with timing.block(f"score_pipeline_{pipeline_name}"):
                    scores = pipeline(dataset_val, dataset_train)
                    if isinstance(scores, dict):
                        score_map = scores
                    else:
                        score_map = {mu_grid[0]: scores}

                with timing.block(f"eval_grid_{pipeline_name}"):
                    acc_per_mu = {}
                    for mu in mu_grid:
                        sim = _pick_score(score_map, mu)
                        preds = classifier(sim)
                        acc_per_mu[mu] = float(np.mean(dataset_val.labels_string == preds))

                best_mu = max(acc_per_mu, key=acc_per_mu.get)
                results[pipeline_name] = {
                    "best_mu": float(best_mu),
                    "accuracy": acc_per_mu[best_mu],
                    "grid": acc_per_mu,
                }

            with self.output().open("w") as f:
                json.dump(results, f, indent=2)

        timing.meta["ended_at_unix"] = float(time.time())
        timing.meta["output_path"] = self.output().path
        timing_path = _write_timing_json(self.output().path, timing.as_dict())
        print(f"[Timing] wrote {timing_path}")

    def output(self):
        return self.output_path(
            "tuning",
            f"mu_grid_train{self.train_ratio}_val{self.val_ratio_of_test}_seed{self.split_seed}.json",
        )


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

@app.command()
def validate(
    extractor: str = typer.Argument(..., help="Feature extractor name"),
    similarity: str = typer.Argument(..., help="Similarity metric"),
):
    """Check if an extractor-similarity combination is valid."""
    e = _canonical_extractor(extractor)
    s = (similarity or "").strip().lower()

    global_extractors = [
        # MegaDescriptor family
        "megadescriptor-l-384",
        "megadescriptor-l-224",
        "megadescriptor-b-224",
        "megadescriptor-s-224",
        "megadescriptor-t-224",
        "megadescriptor-l",
        "megadescriptor-b",
        "megadescriptor-s",
        "megadescriptor-t",
        # DINOv2
        "dinov2-vits14",
        "dinov2-vitb14",
        "dinov2-vitl14",
        # DINOv3
        "dinov3-vits16",
        "dinov3-vitb16",
        "dinov3-vith16plus",
        "dinov3-vit7b16",
        "dinov3-small",
        "dinov3-s",
        "dinov3-b",
        "dinov3-base",
        "dinov3-h+",
        "dinov3-hplus",
        "dinov3-huge",
        "dinov3-7b",
        # CLIP
        "clip-vit-b-32",
    ]
    local_extractors = ["superpoint", "disk", "aliked", "sift"]
    global_similarities = ["cosine"]
    local_similarities = ["lightglue"]

    is_global_extractor = e in global_extractors
    is_local_extractor = e in local_extractors
    is_global_similarity = s in global_similarities
    is_local_similarity = s in local_similarities

    if is_global_extractor and is_local_similarity:
        typer.secho(f"❌ INVALID: {extractor} (global) cannot use {similarity} (local)", fg=typer.colors.RED)
        raise typer.Exit(1)

    if is_local_extractor and is_global_similarity:
        typer.secho(f"❌ INVALID: {extractor} (local) cannot use {similarity} (global)", fg=typer.colors.RED)
        raise typer.Exit(1)

    typer.secho(f"✓ VALID: {extractor} + {similarity}", fg=typer.colors.GREEN)


@app.command()
def list_combinations():
    """Show all valid extractor-similarity combinations."""
    typer.echo("Valid Extractor-Similarity Combinations:\n")

    typer.secho("Global Extractors (single feature vector):", fg=typer.colors.CYAN, bold=True)
    typer.echo("  • MegaDescriptor: megadescriptor-t-224, megadescriptor-s-224, megadescriptor-b-224, megadescriptor-l-224, megadescriptor-l-384")
    typer.echo("  • DINOv2: dinov2-vits14, dinov2-vitb14, dinov2-vitl14")
    typer.echo("  • DINOv3: dinov3-vits16 (dinov3-s), dinov3-vitb16 (dinov3-b), dinov3-vith16plus (dinov3-h+), dinov3-vit7b16 (dinov3-7b)")
    typer.echo("  • CLIP: clip-vit-b-32")
    typer.echo("    Compatible similarities: cosine\n")

    typer.secho("Local Extractors (keypoints + descriptors):", fg=typer.colors.CYAN, bold=True)
    typer.echo("  • superpoint, disk, aliked, sift")
    typer.echo("    Compatible similarities: lightglue\n")

    typer.secho("Examples:", fg=typer.colors.YELLOW, bold=True)
    typer.echo("  python inference.py knn --extractor megadescriptor-l-384 --similarity cosine")
    typer.echo("  python inference.py knn --extractor dinov3-vitb16 --similarity cosine")
    typer.echo("  python inference.py knn --extractor dinov3-h+ --similarity cosine")
    typer.echo("  python inference.py knn --extractor superpoint --similarity lightglue")


@app.command()
def knn(
    data_root: str = typer.Option("~/scratch/ai4animals/visual_eda", "--data-root", "-d", help="Root directory for data storage"),
    extractor: str = typer.Option("megadescriptor-l-384", "--extractor", "-e", help="Feature extractor name"),
    similarity: str = typer.Option("cosine", "--similarity", "-s", help="Similarity metric"),
    calibration: str = typer.Option("isotonic", "--calibration", "-c", help="Calibration method (none/isotonic/logistic)"),
    k: int = typer.Option(1, "--k", help="Number of nearest neighbors"),
    mu: float = typer.Option(0.5, "--mu", help="Local matcher confidence threshold (µ)"),
    train_ratio: float = typer.Option(0.8, "--train-ratio", "--train", help="Closed-set train ratio"),
    val_ratio_of_test: float = typer.Option(0.5, "--val-ratio-of-test", "--val-test", help="Portion of held-out test used as validation"),
    split_seed: int = typer.Option(0, "--seed", help="Split seed"),
    max_identities: int = typer.Option(None, "--max-identities", help="Limit to N most common identities (for faster training)"),
    max_images: int = typer.Option(None, "--max-images", help="Limit to N images per identity (reduces dataset size)"),
    num_workers: int = typer.Option(32, "--num-workers", help="Number of data loading workers"),
):
    """Run basic k-NN classification pipeline."""
    typer.echo("=" * 80)
    typer.echo("k-NN Pipeline Configuration")
    typer.echo("=" * 80)
    typer.echo(f"Data Root:            {data_root}")
    typer.echo(f"Extractor:            {extractor}")
    typer.echo(f"Similarity:           {similarity}")
    typer.echo(f"Calibration Method:   {calibration}")
    typer.echo(f"k-NN:                 {k}")
    typer.echo(f"µ (local matchers):   {mu}")
    test_pool = 1.0 - train_ratio
    typer.echo(f"Train Ratio:          {train_ratio}")
    typer.echo(
        f"Val/Test within test pool: {val_ratio_of_test}/{1 - val_ratio_of_test} "
        f"(final val share {test_pool * val_ratio_of_test:.2f}, test share {test_pool * (1 - val_ratio_of_test):.2f})"
    )
    typer.echo(f"Split Seed:           {split_seed}")
    typer.echo(f"Num Workers:          {num_workers}")
    typer.echo("=" * 80)

    luigi.build(
        [
            EvaluateModel(
                data_root=data_root,
                extractor_name=extractor,
                similarity_name=similarity,
                calibration_name=calibration,
                k=k,
                mu=mu,
                train_ratio=train_ratio,
                val_ratio_of_test=val_ratio_of_test,
                split_seed=split_seed,
                max_identities=max_identities,
                max_images_per_identity=max_images,
                num_workers=num_workers,
            )
        ],
        local_scheduler=True,
    )


@app.command()
def fusion(
    data_root: str = typer.Option("~/scratch/ai4animals/visual_eda", "--data-root", "-d", help="Root directory for data storage"),
    priority: str = typer.Option("megadescriptor-l-384", "--priority", "-p", help="Priority extractor name"),
    calibrated: str = typer.Option(
        "megadescriptor-l-384,superpoint-lightglue,disk-lightglue,aliked-lightglue,sift-lightglue,loftr",
        "--calibrated",
        help="Comma-separated calibrated extractors",
    ),
    calibration: str = typer.Option("isotonic", "--calibration", "-c", help="Calibration method (none/isotonic/logistic)"),
    k: int = typer.Option(1, "--k", help="Number of nearest neighbors"),
    mu: float = typer.Option(0.5, "--mu", help="Local matcher confidence threshold (µ)"),
    tuned_mu: str = typer.Option(None, "--tuned-mu", help="Path to JSON output from tune-mu (per-pipeline µ map)"),
    budget: int = typer.Option(300, "--budget", "-b", help="Shortlisting budget B"),
    train_ratio: float = typer.Option(0.8, "--train-ratio", "--train", help="Train split ratio"),
    val_ratio_of_test: float = typer.Option(0.5, "--val-ratio-of-test", "--val-test", help="Portion of held-out test used as validation"),
    split_seed: int = typer.Option(0, "--seed", help="Split seed"),
    max_identities: int = typer.Option(None, "--max-identities", help="Limit to N most common identities (for faster training)"),
    max_images_per_identity: int = typer.Option(None, "--max-images", help="Limit to N images per identity (reduces dataset size)"),
    num_workers: int = typer.Option(32, "--num-workers", help="Number of data loading workers"),
):
    """Run WildFusion multi-pipeline system."""
    calibrated_extractors = [x.strip() for x in calibrated.split(",")]

    typer.secho("\n" + "=" * 80, fg=typer.colors.CYAN)
    typer.secho("WildFusion Pipeline Configuration", fg=typer.colors.CYAN, bold=True)
    typer.secho("=" * 80 + "\n", fg=typer.colors.CYAN)
    typer.echo(f"Data Root:            {data_root}")
    typer.echo(f"Priority Extractor:   {priority}")
    typer.echo(f"Calibrated Extractors: {', '.join(calibrated_extractors)}")
    typer.echo(f"Calibration Method:   {calibration}")
    typer.echo(f"k-NN:                 {k}")
    typer.echo(f"Shortlisting Budget:  {budget}")
    typer.echo(f"µ (local matchers):   {mu}")
    test_pool = 1.0 - train_ratio
    typer.echo(f"Train Ratio:          {train_ratio}")
    typer.echo(
        f"Val/Test within test pool: {val_ratio_of_test}/{1 - val_ratio_of_test} "
        f"(final val share {test_pool * val_ratio_of_test:.2f}, test share {test_pool * (1 - val_ratio_of_test):.2f})"
    )
    typer.echo(f"Split Seed:           {split_seed}")
    typer.echo(f"Num Workers:          {num_workers}")
    typer.secho("\n" + "=" * 80 + "\n", fg=typer.colors.CYAN)

    luigi.build(
        [
            EvaluateWildFusion(
                data_root=data_root,
                priority_extractor=priority,
                calibrated_extractors=calibrated_extractors,
                calibration_name=calibration,
                k=k,
                B=budget,
                mu=mu,
                tuned_mu_path=tuned_mu,
                train_ratio=train_ratio,
                val_ratio_of_test=val_ratio_of_test,
                split_seed=split_seed,
                max_identities=max_identities,
                max_images_per_identity=max_images_per_identity,
                num_workers=num_workers,
            )
        ],
        local_scheduler=True,
    )


@app.command()
def tune_mu(
    data_root: str = typer.Option("~/scratch/ai4animals/visual_eda", "--data-root", "-d", help="Root directory for data storage"),
    pipelines: str = typer.Option(
        "superpoint-lightglue,disk-lightglue,aliked-lightglue,sift-lightglue,loftr",
        "--pipelines",
        "-p",
        help="Comma-separated pipelines to tune",
    ),
    mu_candidates: str = typer.Option("0.2,0.4,0.5,0.6,0.8", "--mu-grid", help="Comma-separated µ candidates"),
    train_ratio: float = typer.Option(0.8, "--train-ratio", "--train", help="Train ratio"),
    val_ratio_of_test: float = typer.Option(0.5, "--val-ratio-of-test", "--val-test", help="Portion of held-out test used as validation"),
    split_seed: int = typer.Option(0, "--seed", help="Split seed"),
    max_identities: int = typer.Option(None, "--max-identities", help="Limit to N most common identities"),
    max_images: int = typer.Option(None, "--max-images", help="Limit to N images per identity"),
    k: int = typer.Option(1, "--k", help="k for k-NN accuracy during tuning"),
    num_workers: int = typer.Option(32, "--num-workers", help="Number of data loading workers"),
):
    """Tune µ thresholds on val vs. train for local pipelines."""
    pipelines_list = [x.strip() for x in pipelines.split(",")]
    mu_list = [float(x.strip()) for x in mu_candidates.split(",")]

    typer.secho("\nµ Tuning Configuration", fg=typer.colors.CYAN, bold=True)
    typer.echo(f"Pipelines:            {pipelines_list}")
    typer.echo(f"µ grid:               {mu_list}")
    typer.echo(f"Train ratio:          {train_ratio}")
    typer.echo(f"Val ratio of test:    {val_ratio_of_test}")
    typer.echo(f"Split seed:           {split_seed}")
    typer.echo(f"Num Workers:          {num_workers}")

    luigi.build(
        [
            TuneMu(
                data_root=data_root,
                pipelines_to_tune=pipelines_list,
                mu_candidates=mu_list,
                train_ratio=train_ratio,
                val_ratio_of_test=val_ratio_of_test,
                split_seed=split_seed,
                max_identities=max_identities,
                max_images_per_identity=max_images,
                k=k,
                num_workers=num_workers,
            )
        ],
        local_scheduler=True,
    )


@app.command()
def summarize(
    data_root: str = typer.Option("~/scratch/ai4animals/visual_eda", "--data-root", "-d", help="Root directory for data storage"),
    pipeline: str = typer.Option("all", "--pipeline", "-p", help="Pipeline to summarize (knn/fusion/all)"),
    sort_by: str = typer.Option("accuracy", "--sort-by", "-s", help="Sort results by (accuracy/ece)"),
    fmt: str = typer.Option("table", "--format", "-f", help="Output format: table|csv"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Optional path to write the summarized table (CSV if --format=csv)"),
):
    """Summarize results from JSON files as a pandas table."""
    processed_path = Path(data_root).expanduser() / "processed"

    results = []

    if pipeline in ["knn", "all"]:
        knn_results_dir = processed_path / "results_knn"
        if knn_results_dir.exists():
            for json_file in knn_results_dir.glob("*.json"):
                if json_file.name.endswith("_timing.json"):
                    continue
                with open(json_file) as f:
                    result = json.load(f)
                    result["pipeline"] = "knn"
                    result["file"] = json_file.name
                    results.append(result)

    if pipeline in ["fusion", "all"]:
        fusion_results_dir = processed_path / "results_wildfusion"
        if fusion_results_dir.exists():
            for json_file in fusion_results_dir.glob("*.json"):
                if json_file.name.endswith("_timing.json"):
                    continue
                with open(json_file) as f:
                    result = json.load(f)
                    result["pipeline"] = "wildfusion"
                    result["file"] = json_file.name
                    results.append(result)

    if not results:
        typer.secho("No results found!", fg=typer.colors.RED)
        return

    df = pd.DataFrame(results)
    if df.empty:
        typer.secho("No results found!", fg=typer.colors.RED)
        return

    df["model"] = df.apply(
        lambda r: r.get("extractor") if r.get("pipeline") == "knn" else r.get("priority_extractor"),
        axis=1,
    )
    df["sim"] = df.apply(lambda r: r.get("similarity") if r.get("pipeline") == "knn" else "-", axis=1)
    df["calibrated"] = df.apply(
        lambda r: ",".join(r.get("calibrated_extractors", [])) if r.get("pipeline") == "wildfusion" else "-",
        axis=1,
    )

    for col in ["accuracy", "ece", "k", "B"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    ascending = False if sort_by == "accuracy" else True
    if sort_by in df.columns:
        df = df.sort_values(by=sort_by, ascending=ascending, kind="mergesort")

    cols = ["pipeline", "model", "sim", "calibrated", "calibration", "k", "B", "accuracy", "ece", "file"]
    cols = [c for c in cols if c in df.columns]
    view = df[cols].copy()

    if "accuracy" in view.columns:
        view["accuracy"] = (view["accuracy"] * 100).map(lambda x: f"{x:.2f}%")
    if "ece" in view.columns:
        view["ece"] = (view["ece"] * 100).map(lambda x: f"{x:.2f}%")

    if fmt == "csv":
        if output is None:
            typer.echo(view.to_csv(index=False))
        else:
            out_path = Path(output).expanduser()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            view.to_csv(out_path, index=False)
            typer.secho(f"Wrote CSV to {out_path}", fg=typer.colors.GREEN)
    else:
        typer.secho(f"\n{'=' * 80}", fg=typer.colors.CYAN)
        typer.secho(f"Results Summary ({len(view)} experiments)", fg=typer.colors.CYAN, bold=True)
        typer.secho(f"{'=' * 80}\n", fg=typer.colors.CYAN)
        typer.echo(view.to_string(index=False))


if __name__ == "__main__":
    app()
