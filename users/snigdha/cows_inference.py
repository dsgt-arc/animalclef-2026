"""
cow_baselines_paper_aligned.py

Implements three baselines aligned with:
- WildlifeDatasets toolkit paper (arXiv:2311.09118): standardized splits + 1-NN retrieval.  
- WildFusion paper (arXiv:2408.12934): calibrated score fusion of global + local matchers. 

Baselines:
1) global: deep embedding (e.g., MegaDescriptor / DINO / CLIP via wildlife-tools DeepFeatures) + cosine + 1-NN
2) local: local matcher (e.g., SuperPoint+LightGlue or LoFTR) score + 1-NN
3) fusion: WildFusion calibrated fusion of multiple pipelines + shortlist budget B

Dataset expectation (your cows):
data_root/
  cow_1/*.jpg
  cow_2/*.jpg
  ...
  cow_13/*.jpg
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import typer

# WildlifeDatasets toolkit: provides split utilities like ClosedSetSplit
from wildlife_datasets import splits

# WildlifeTools: provides datasets, feature extractors, similarity pipelines, calibration, and kNN inference
from wildlife_tools.data import ImageDataset
from wildlife_tools.inference import KnnClassifier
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

app = typer.Typer(help="Cow ReID baselines aligned with WildlifeDatasets + WildFusion papers")


# -----------------------------------------------------------------------------
# Minimal metadata wrapper (mimics what WildlifeDatasets dataset objects provide)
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
    for cow_dir in sorted([p for p in root.iterdir() if p.is_dir()]):
        cow_id = cow_dir.name  # e.g., cow_1
        # common image extensions
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        for img_path in sorted(cow_dir.rglob("*")):
            if img_path.suffix.lower() in exts:
                # Store relative to root because ImageDataset(root=...) expects that pattern commonly
                rel = img_path.relative_to(root)
                rows.append({"path": str(rel), "identity": cow_id})

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"No images found under: {root}")

    return SimpleMetadata(root=str(root), df=df)


def make_splits_closed_set(
    metadata: SimpleMetadata,
    train_ratio: float = 0.7,
    val_ratio_of_test: float = 0.5,
    seed: int = 0,
) -> Dict[str, np.ndarray]:
    """
    Paper-style closed-set:
      - train set (gallery/database)
      - test pool split into val (for calibration) and test (final query)
    """
    splitter = splits.ClosedSetSplit(train_ratio, seed=seed)
    idx_train, idx_testpool = splitter.split(metadata.df)[0]

    # Split testpool into val and test
    rng = np.random.default_rng(seed)
    idx_testpool = np.array(idx_testpool)
    rng.shuffle(idx_testpool)
    n_val = int(round(len(idx_testpool) * val_ratio_of_test))
    idx_val = idx_testpool[:n_val]
    idx_test = idx_testpool[n_val:]

    return {"idx_train": idx_train, "idx_val": idx_val, "idx_test": idx_test}


def topk_accuracy(y_true: np.ndarray, topk_preds: List[List[str]], k: int) -> float:
    correct = 0
    for yt, preds in zip(y_true, topk_preds):
        if yt in preds[:k]:
            correct += 1
    return correct / len(y_true)


def write_json(path: str, payload: dict) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump(payload, f, indent=2)
    return str(p)


# -----------------------------------------------------------------------------
# Pipeline builders (global / local / fusion)
# -----------------------------------------------------------------------------
def build_global_pipeline(extractor: str, device: str) -> SimilarityPipeline:
    """
    Global = single embedding vector per image + cosine similarity.
    extractor examples (depend on wildlife-tools version):
      - "megadescriptor-l-384"
      - "dinov2-vitb14"
      - "clip-vit-b-32"
    """
    features = DeepFeatures(extractor=extractor, device=device)
    sim = CosineSimilarity()
    return SimilarityPipeline(features, sim)


def build_local_pipeline(local: str, mu: float, device: str) -> SimilarityPipeline:
    """
    Local = keypoints/desc + matching -> score.
    Common choices in WildFusion paper:
      - LoFTR
      - SuperPoint + LightGlue
    µ is the confidence threshold; µ=0.5 is a robust default in the paper. 
    """
    local = local.lower().strip()
    if local == "loftr":
        # LoFTR does detection+matching end-to-end
        sim = MatchLOFTR(mu=mu, device=device)
        return SimilarityPipeline(None, sim)  # similarity-only pipeline in some versions

    # Otherwise use a detector/descriptor + LightGlue matcher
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
    Score calibration per WildFusion:
      - isotonic (with strict monotonic interpolation)
      - logistic (Platt scaling)
    Calibration maps scores to [0,1] to enable fusion. 
    """
    name = name.lower().strip()
    if name == "isotonic":
        return IsotonicCalibration()
    if name == "logistic":
        return LogisticCalibration()
    if name == "none":
        return None
    raise ValueError(f"Unknown calibration: {name}")


def device_auto() -> str:
    # wildlife-tools and torch typically respect "cuda" if available
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


# -----------------------------------------------------------------------------
# Commands
# -----------------------------------------------------------------------------
@app.command()
def global_baseline(
    data_root: str = typer.Option(..., "--data-root", help="Path to cows folder"),
    extractor: str = typer.Option("clip-vit-b-32", "--extractor", help="Global extractor name"),
    train_ratio: float = typer.Option(0.7, "--train-ratio"),
    val_ratio_of_test: float = typer.Option(0.5, "--val-ratio-of-test"),
    seed: int = typer.Option(0, "--seed"),
    out_json: str = typer.Option("outputs/global_results.json", "--out-json"),
):
    meta = build_cows_metadata(data_root)
    idx = make_splits_closed_set(meta, train_ratio=train_ratio, val_ratio_of_test=val_ratio_of_test, seed=seed)

    df_train = meta.df.loc[idx["idx_train"]].reset_index(drop=True)
    df_test = meta.df.loc[idx["idx_test"]].reset_index(drop=True)

    dataset_train = ImageDataset(df_train, meta.root)
    dataset_test = ImageDataset(df_test, meta.root)

    device = device_auto()
    pipe = build_global_pipeline(extractor=extractor, device=device)

    # Similarity matrix: (n_test, n_train)
    sim = pipe(dataset_test, dataset_train)

    # 1-NN / kNN classification in embedding space (papers use k=1 as default)
    k = 5
    classifier = KnnClassifier(k=k, database_labels=dataset_train.labels_string)
    topk_preds = classifier.predict_topk(sim, k=k)  # list[list[str]] in many versions
    y_true = np.array(dataset_test.labels_string)

    top1 = topk_accuracy(y_true, topk_preds, k=1)
    top5 = topk_accuracy(y_true, topk_preds, k=5)

    payload = {
        "method": "global",
        "extractor": extractor,
        "device": device,
        "train_ratio": train_ratio,
        "val_ratio_of_test": val_ratio_of_test,
        "seed": seed,
        "num_identities": meta.n_identities,
        "num_images_total": meta.n_images,
        "gallery_images": int(len(df_train)),
        "query_images": int(len(df_test)),
        "top1_acc": float(top1),
        "top5_acc": float(top5),
    }

    path = write_json(out_json, payload)
    typer.echo(json.dumps(payload, indent=2))
    typer.echo(f"Saved: {path}")


@app.command()
def local_baseline(
    data_root: str = typer.Option(..., "--data-root"),
    pipeline: str = typer.Option("loftr", "--pipeline", help="loftr or superpoint-lightglue, disk-lightglue, ..."),
    mu: float = typer.Option(0.5, "--mu", help="Local confidence threshold µ"),
    calibration: str = typer.Option("isotonic", "--calibration", help="none/isotonic/logistic"),
    train_ratio: float = typer.Option(0.7, "--train-ratio"),
    val_ratio_of_test: float = typer.Option(0.5, "--val-ratio-of-test"),
    seed: int = typer.Option(0, "--seed"),
    out_json: str = typer.Option("outputs/local_results.json", "--out-json"),
):
    meta = build_cows_metadata(data_root)
    idx = make_splits_closed_set(meta, train_ratio=train_ratio, val_ratio_of_test=val_ratio_of_test, seed=seed)

    df_train = meta.df.loc[idx["idx_train"]].reset_index(drop=True)
    df_val = meta.df.loc[idx["idx_val"]].reset_index(drop=True)
    df_test = meta.df.loc[idx["idx_test"]].reset_index(drop=True)

    dataset_train = ImageDataset(df_train, meta.root)
    dataset_val = ImageDataset(df_val, meta.root)
    dataset_test = ImageDataset(df_test, meta.root)

    device = device_auto()
    pipe = build_local_pipeline(local=pipeline, mu=mu, device=device)

    # Optional calibration (WildFusion idea applied even to a single score)
    cal = make_calibrator(calibration)
    if cal is not None:
        # Fit calibration to map scores -> [0,1] “probability same id” 
        cal.fit(pipe, dataset_val, dataset_train)
        pipe = SimilarityPipeline(pipe.features, pipe.similarity, calibration=cal)

    sim = pipe(dataset_test, dataset_train)

    k = 5
    classifier = KnnClassifier(k=k, database_labels=dataset_train.labels_string)
    topk_preds = classifier.predict_topk(sim, k=k)
    y_true = np.array(dataset_test.labels_string)

    top1 = topk_accuracy(y_true, topk_preds, k=1)
    top5 = topk_accuracy(y_true, topk_preds, k=5)

    payload = {
        "method": "local",
        "pipeline": pipeline,
        "mu": mu,
        "calibration": calibration,
        "device": device,
        "train_ratio": train_ratio,
        "val_ratio_of_test": val_ratio_of_test,
        "seed": seed,
        "num_identities": meta.n_identities,
        "num_images_total": meta.n_images,
        "gallery_images": int(len(df_train)),
        "val_images": int(len(df_val)),
        "query_images": int(len(df_test)),
        "top1_acc": float(top1),
        "top5_acc": float(top5),
    }

    path = write_json(out_json, payload)
    typer.echo(json.dumps(payload, indent=2))
    typer.echo(f"Saved: {path}")


@app.command()
def fusion_baseline(
    data_root: str = typer.Option(..., "--data-root"),
    # “priority” is the cheap global score used for shortlisting (WildFusion shortlist strategy) 
    priority_global: str = typer.Option("clip-vit-b-32", "--priority-global"),
    locals: str = typer.Option("loftr,superpoint-lightglue", "--locals", help="Comma-separated local pipelines"),
    calibration: str = typer.Option("isotonic", "--calibration", help="none/isotonic/logistic"),
    mu: float = typer.Option(0.5, "--mu"),
    budget_B: int = typer.Option(300, "--budget", help="Shortlisting budget B per query"),
    train_ratio: float = typer.Option(0.7, "--train-ratio"),
    val_ratio_of_test: float = typer.Option(0.5, "--val-ratio-of-test"),
    seed: int = typer.Option(0, "--seed"),
    out_json: str = typer.Option("outputs/fusion_results.json", "--out-json"),
):
    meta = build_cows_metadata(data_root)
    idx = make_splits_closed_set(meta, train_ratio=train_ratio, val_ratio_of_test=val_ratio_of_test, seed=seed)

    df_train = meta.df.loc[idx["idx_train"]].reset_index(drop=True)
    df_val = meta.df.loc[idx["idx_val"]].reset_index(drop=True)
    df_test = meta.df.loc[idx["idx_test"]].reset_index(drop=True)

    dataset_train = ImageDataset(df_train, meta.root)
    dataset_val = ImageDataset(df_val, meta.root)
    dataset_test = ImageDataset(df_test, meta.root)

    device = device_auto()

    # Build pipelines to fuse: one global + multiple local
    cal = make_calibrator(calibration)

    priority_pipe = build_global_pipeline(extractor=priority_global, device=device)
    fused_pipes: List[SimilarityPipeline] = [priority_pipe]

    for lp in [x.strip() for x in locals.split(",") if x.strip()]:
        fused_pipes.append(build_local_pipeline(local=lp, mu=mu, device=device))

    # WildFusion: calibrate each score into [0,1], then average calibrated scores. 
    wf = WildFusion(pipelines=fused_pipes, calibration=cal, priority_pipeline=priority_pipe)

    if cal is not None:
        # Fit calibration on (val vs train)
        wf.fit_calibration(dataset_val, dataset_train)

    # Inference with shortlist budget B (compute expensive locals only for top-B from global) 
    sim = wf(dataset_test, dataset_train, B=budget_B)

    k = 5
    classifier = KnnClassifier(k=k, database_labels=dataset_train.labels_string)
    topk_preds = classifier.predict_topk(sim, k=k)
    y_true = np.array(dataset_test.labels_string)

    top1 = topk_accuracy(y_true, topk_preds, k=1)
    top5 = topk_accuracy(y_true, topk_preds, k=5)

    payload = {
        "method": "fusion",
        "priority_global": priority_global,
        "locals": [x.strip() for x in locals.split(",") if x.strip()],
        "mu": mu,
        "calibration": calibration,
        "budget_B": budget_B,
        "device": device,
        "train_ratio": train_ratio,
        "val_ratio_of_test": val_ratio_of_test,
        "seed": seed,
        "num_identities": meta.n_identities,
        "num_images_total": meta.n_images,
        "gallery_images": int(len(df_train)),
        "val_images": int(len(df_val)),
        "query_images": int(len(df_test)),
        "top1_acc": float(top1),
        "top5_acc": float(top5),
    }

    path = write_json(out_json, payload)
    typer.echo(json.dumps(payload, indent=2))
    typer.echo(f"Saved: {path}")


if __name__ == "__main__":
    app()
