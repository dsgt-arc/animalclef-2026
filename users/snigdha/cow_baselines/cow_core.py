from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from wildlife_datasets import splits
from wildlife_tools.data import ImageDataset
from wildlife_tools.similarity import (
    CosineSimilarity,
    MatchLightGlue,
    MatchLOFTR,
    SimilarityPipeline,
    WildFusion,
)
from wildlife_tools.similarity.calibration import IsotonicCalibration, LogisticCalibration
from wildlife_tools.features import (
    DeepFeatures,
    SuperPointExtractor,
    DiskExtractor,
    AlikedExtractor,
    SiftExtractor,
)


# -----------------------------------------------------------------------------
# Metadata wrapper
# -----------------------------------------------------------------------------
@dataclass
class SimpleMetadata:
    root: str
    df: pd.DataFrame
    col_path: str = "path"
    col_label: str = "identity"

    @property
    def n_identities(self) -> int:
        return int(self.df[self.col_label].nunique())

    @property
    def n_images(self) -> int:
        return int(len(self.df))


def build_cows_metadata(data_root: str) -> SimpleMetadata:
    root = Path(data_root).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"data_root does not exist: {root}")

    rows = []
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for cow_dir in sorted([p for p in root.iterdir() if p.is_dir()]):
        cow_id = cow_dir.name
        for img_path in sorted(cow_dir.rglob("*")):
            if img_path.suffix.lower() in exts:
                rel = img_path.relative_to(root)
                rows.append({"path": str(rel), "identity": cow_id})

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"No images found under: {root}")

    return SimpleMetadata(root=str(root), df=df)


# -----------------------------------------------------------------------------
# Split 
# -----------------------------------------------------------------------------
def make_closed_set_splits_paper(
    metadata: SimpleMetadata,
    train_ratio: float = 0.8,     # WildlifeDatasets typical closed-set database/query split
    cal_ratio_of_query: float = 0.5,  # WildFusion: carve calibration from the query pool
    seed: int = 0,
) -> Dict[str, np.ndarray]:
    """
    Produces:
      - idx_train: database/gallery (reference set)
      - idx_cal:   calibration queries (for score calibration; subset of query pool)
      - idx_test:  evaluation queries (remaining query pool)

    This mirrors the common reproduction setup:
      ClosedSetSplit(train_ratio) -> train + query_pool
      query_pool split into cal/test for calibration-driven methods (WildFusion).
    """
    splitter = splits.ClosedSetSplit(train_ratio, seed=seed)
    idx_train, idx_querypool = splitter.split(metadata.df)[0]

    rng = np.random.default_rng(seed)
    idx_querypool = np.array(idx_querypool)
    rng.shuffle(idx_querypool)

    n_cal = int(round(len(idx_querypool) * cal_ratio_of_query))
    idx_cal = idx_querypool[:n_cal]
    idx_test = idx_querypool[n_cal:]

    return {"idx_train": idx_train, "idx_cal": idx_cal, "idx_test": idx_test}


def top1_accuracy(y_true: np.ndarray, top1_preds: List[str]) -> float:
    # Paper emphasis is typically CMC-1 / top-1
    correct = (y_true == np.array(top1_preds)).sum()
    return float(correct) / float(len(y_true))


def write_json(path: str, payload: dict) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump(payload, f, indent=2)
    return str(p)


def device_auto() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


# -----------------------------------------------------------------------------
# Pipeline builders
# -----------------------------------------------------------------------------
def build_global_pipeline(extractor: str, device: str) -> SimilarityPipeline:
    features = DeepFeatures(extractor=extractor, device=device)
    sim = CosineSimilarity()
    return SimilarityPipeline(features, sim)


def build_local_pipeline(local: str, mu: float, device: str) -> SimilarityPipeline:
    local = local.lower().strip()
    if local == "loftr":
        sim = MatchLOFTR(mu=mu, device=device)
        return SimilarityPipeline(None, sim)

    if local == "superpoint-lightglue":
        feat = SuperPointExtractor(device=device)
    elif local == "disk-lightglue":
        feat = DiskExtractor(device=device)
    elif local == "aliked-lightglue":
        feat = AlikedExtractor(device=device)
    elif local == "sift-lightglue":
        feat = SiftExtractor()
    else:
        raise ValueError(f"Unknown local pipeline: {local}")

    sim = MatchLightGlue(mu=mu, device=device)
    return SimilarityPipeline(feat, sim)


def make_calibrator(name: str):
    """
    WildFusion discusses isotonic and logistic calibration.
    We'll keep both; default isotonic.
    """
    name = name.lower().strip()
    if name == "isotonic":
        return IsotonicCalibration()
    if name == "logistic":
        return LogisticCalibration()
    if name == "none":
        return None
    raise ValueError(f"Unknown calibration: {name}")


def build_wildfusion(
    priority_global: str,
    locals_csv: str,
    mu: float,
    calibration: str,
    device: str,
) -> WildFusion:
    cal = make_calibrator(calibration)

    priority_pipe = build_global_pipeline(extractor=priority_global, device=device)
    fused = [priority_pipe]

    for lp in [x.strip() for x in locals_csv.split(",") if x.strip()]:
        fused.append(build_local_pipeline(local=lp, mu=mu, device=device))

    # WildFusion: calibrate each pipeline -> fuse (equal weights) + shortlist from priority pipeline
    return WildFusion(pipelines=fused, calibration=cal, priority_pipeline=priority_pipe)


def make_datasets(meta: SimpleMetadata, idx: Dict[str, np.ndarray]):
    df_train = meta.df.loc[idx["idx_train"]].reset_index(drop=True)
    df_cal = meta.df.loc[idx["idx_cal"]].reset_index(drop=True)
    df_test = meta.df.loc[idx["idx_test"]].reset_index(drop=True)

    dataset_train = ImageDataset(df_train, meta.root)
    dataset_cal = ImageDataset(df_cal, meta.root)
    dataset_test = ImageDataset(df_test, meta.root)

    return df_train, df_cal, df_test, dataset_train, dataset_cal, dataset_test
