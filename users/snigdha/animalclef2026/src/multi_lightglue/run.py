#!/usr/bin/env python3
"""
AnimalCLEF2026 — Multi-Descriptor LightGlue Ensemble Pipeline.

Reproduces the approach described by the friend:
  - 4 LightGlue backends: DISK, SuperPoint, ALIKED, SIFT
  - Each extracts keypoints and matches pairwise via LightGlue
  - Ensemble: sum normalized match counts across all 4 descriptors
  - Cluster per species via Agglomerative Clustering (auto-k via silhouette)
  - Optional: species-specific color normalization for nocturnal species (lynx)

Usage:
  python -m multi_lightglue.run \
    --data-dir /path/to/AnimalCLEF2026 \
    --output-dir results/multi_lg \
    --device cuda \
    --color-norm-species lynx
"""
import argparse
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("multi_lightglue")

# ── Descriptor backend configs ────────────────────────────────────────────────

BACKENDS = {
    "disk": {
        "extractor_cls": "DISK",
        "lightglue_name": "disk",
        "max_keypoints": 2048,
    },
    "superpoint": {
        "extractor_cls": "SuperPoint",
        "lightglue_name": "superpoint",
        "max_keypoints": 2048,
    },
    "aliked": {
        "extractor_cls": "ALIKED",
        "lightglue_name": "aliked",
        "max_keypoints": 2048,
    },
    "sift": {
        "extractor_cls": "SIFTFeature",
        "lightglue_name": "sift",
        "max_keypoints": 2048,
    },
}


# ── Feature extraction ────────────────────────────────────────────────────────

def load_extractor(backend_name: str, max_keypoints: int, device: str):
    """Load the appropriate kornia feature extractor."""
    from kornia.feature import DISK as DISKDetector

    cfg = BACKENDS[backend_name]

    if backend_name == "disk":
        extractor = DISKDetector.from_pretrained("depth").to(device)
        return extractor, "disk"
    elif backend_name == "sift":
        from kornia.feature import SIFTFeature
        extractor = SIFTFeature(num_features=max_keypoints).to(device)
        return extractor, "sift"
    elif backend_name == "superpoint":
        # kornia doesn't have standalone SuperPoint, use LightGlueMatcher integrated
        return None, "superpoint"
    elif backend_name == "aliked":
        # kornia doesn't have standalone ALIKED, use LightGlueMatcher integrated
        return None, "aliked"
    else:
        raise ValueError(f"Unknown backend: {backend_name}")


def image_to_tensor(path: str, device: str, max_size: int = 1024) -> torch.Tensor:
    """Load image as (1, 1, H, W) grayscale float tensor for keypoint extraction."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    h, w = img.shape
    if max(h, w) > max_size:
        scale = max_size / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
    tensor = torch.from_numpy(img).float() / 255.0
    return tensor.unsqueeze(0).unsqueeze(0).to(device)


def image_to_rgb_tensor(path: str, device: str, max_size: int = 1024) -> torch.Tensor:
    """Load image as (1, 3, H, W) RGB float tensor."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    if max(h, w) > max_size:
        scale = max_size / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
    tensor = torch.from_numpy(img).float().permute(2, 0, 1) / 255.0
    return tensor.unsqueeze(0).to(device)


# ── Pairwise matching using a single backend ──────────────────────────────────

def extract_keypoints_disk(extractor, img_tensor):
    """Extract DISK keypoints. Returns dict with keypoints, descriptors, image_size."""
    with torch.no_grad():
        features = extractor(img_tensor, n=2048, pad_if_not_divisible=True)
    kp = features[0].keypoints       # (K, 2)
    desc = features[0].descriptors    # (K, D)
    h, w = img_tensor.shape[-2:]
    return {
        "keypoints": kp.unsqueeze(0),
        "descriptors": desc.unsqueeze(0),
        "image_size": torch.tensor([[h, w]], device=img_tensor.device),
    }


def extract_keypoints_sift(extractor, img_tensor):
    """Extract SIFT keypoints via kornia. Returns dict."""
    with torch.no_grad():
        kp, _, desc = extractor(img_tensor)
    h, w = img_tensor.shape[-2:]
    return {
        "keypoints": kp[:, :, :2],  # (1, K, 2) - just xy
        "descriptors": desc,
        "image_size": torch.tensor([[h, w]], device=img_tensor.device),
    }


def compute_pairwise_matches_integrated(
    image_paths: list[str],
    backend_name: str,
    device: str,
    cache_path: Path | None = None,
    max_keypoints: int = 2048,
    candidate_pairs: list[tuple[int, int]] | None = None,
) -> np.ndarray:
    """Compute (N, N) pairwise match-count matrix using LightGlue.

    If candidate_pairs is given, only those pairs are matched.
    Otherwise all O(n²) pairs are matched.
    """
    if cache_path is not None and cache_path.exists():
        logger.info("  [%s] Loading cached similarity from %s", backend_name, cache_path)
        return np.load(cache_path)

    from kornia.feature import LightGlue

    n = len(image_paths)
    sim = np.zeros((n, n), dtype=np.float32)
    np.fill_diagonal(sim, 1.0)

    # Pre-extract all keypoints
    logger.info("  [%s] Extracting keypoints for %d images...", backend_name, n)

    kp_cache = {}

    if backend_name == "disk":
        from kornia.feature import DISK as DISKDetector
        extractor = DISKDetector.from_pretrained("depth").to(device)
        for i, path in enumerate(image_paths):
            try:
                tensor = image_to_tensor(path, device)
                # DISK expects (B, 1, H, W) or (B, 3, H, W)
                kp_cache[i] = extract_keypoints_disk(extractor, tensor)
            except Exception as e:
                logger.debug("  [disk] Failed for %s: %s", path, e)
            if (i + 1) % 200 == 0:
                logger.info("  [disk] Extracted: %d / %d", i + 1, n)
        del extractor
        torch.cuda.empty_cache()

    elif backend_name == "sift":
        from kornia.feature import SIFTFeature
        extractor = SIFTFeature(num_features=max_keypoints).to(device)
        for i, path in enumerate(image_paths):
            try:
                tensor = image_to_tensor(path, device)
                kp_cache[i] = extract_keypoints_sift(extractor, tensor)
            except Exception as e:
                logger.debug("  [sift] Failed for %s: %s", path, e)
            if (i + 1) % 200 == 0:
                logger.info("  [sift] Extracted: %d / %d", i + 1, n)
        del extractor
        torch.cuda.empty_cache()

    elif backend_name in ("superpoint", "aliked"):
        # These don't have standalone kornia extractors easily.
        # Use the raw LightGlue approach: we'll match full images inline.
        # For these, we skip pre-extraction and do full matching below.
        pass

    # Load LightGlue matcher
    lg = LightGlue(backend_name, filter_threshold=0.1).eval().to(device)

    # If we have pre-extracted keypoints, just do matching
    if kp_cache:
        if candidate_pairs is not None:
            pairs_to_match = [(i, j) for i, j in candidate_pairs
                              if i in kp_cache and j in kp_cache]
        else:
            pairs_to_match = [(i, j) for i in range(n) for j in range(i + 1, n)
                              if i in kp_cache and j in kp_cache]

        total_pairs = len(pairs_to_match)
        logger.info("  [%s] Matching %d pairs...", backend_name, total_pairs)

        for pair_idx, (i, j) in enumerate(pairs_to_match):
            try:
                data = {
                    "image0": kp_cache[i],
                    "image1": kp_cache[j],
                }
                with torch.no_grad():
                    result = lg(data)
                matches = result["matches0"][0].cpu().numpy()
                n_matches = (matches >= 0).sum()
                ki = kp_cache[i]["keypoints"].shape[1]
                kj = kp_cache[j]["keypoints"].shape[1]
                denom = max(np.sqrt(ki * kj), 1.0)
                score = float(n_matches / denom)
                sim[i, j] = score
                sim[j, i] = score
            except Exception as e:
                logger.debug("  [%s] Match failed (%d, %d): %s", backend_name, i, j, e)

            if (pair_idx + 1) % 5000 == 0:
                logger.info("  [%s] Matched: %d / %d pairs", backend_name, pair_idx + 1, total_pairs)
    else:
        # superpoint / aliked: need to use a different extraction approach
        # Use kornia's LAF-based detection or fallback
        logger.info("  [%s] Using image-level matching (no precomputed kp)...", backend_name)
        sim = _match_with_integrated_pipeline(
            image_paths, backend_name, device, max_keypoints,
            candidate_pairs=candidate_pairs,
        )

    del lg
    torch.cuda.empty_cache()

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, sim)
        logger.info("  [%s] Saved similarity to %s", backend_name, cache_path)

    return sim


def _match_with_integrated_pipeline(
    image_paths: list[str],
    backend_name: str,
    device: str,
    max_keypoints: int,
    candidate_pairs: list[tuple[int, int]] | None = None,
) -> np.ndarray:
    """Fallback: use kornia's LocalFeatureMatcher for superpoint/aliked.

    These backends don't have easy standalone extractors in kornia, so we use
    the integrated matcher that does extraction + matching in one pass.
    """
    from kornia.feature import LightGlueMatcher, LocalFeature, LocalFeatureMatcher
    from kornia.feature import SIFTFeature

    n = len(image_paths)
    sim = np.zeros((n, n), dtype=np.float32)
    np.fill_diagonal(sim, 1.0)

    # LightGlueMatcher handles extraction internally
    matcher = LightGlueMatcher(backend_name).eval().to(device)

    # Pre-load images as tensors
    logger.info("  [%s] Loading images...", backend_name)
    tensors = {}
    for i, path in enumerate(image_paths):
        try:
            tensors[i] = image_to_tensor(path, device)
        except Exception as e:
            logger.debug("  [%s] Failed to load %s: %s", backend_name, path, e)
        if (i + 1) % 200 == 0:
            logger.info("  [%s] Loaded: %d / %d", backend_name, i + 1, n)

    if candidate_pairs is not None:
        pairs_to_match = [(i, j) for i, j in candidate_pairs
                          if i in tensors and j in tensors]
    else:
        pairs_to_match = [(i, j) for i in range(n) for j in range(i + 1, n)
                          if i in tensors and j in tensors]

    total_pairs = len(pairs_to_match)
    logger.info("  [%s] Matching %d pairs...", backend_name, total_pairs)

    for pair_idx, (i, j) in enumerate(pairs_to_match):
        try:
            input_dict = {
                "image0": tensors[i],
                "image1": tensors[j],
            }
            with torch.no_grad():
                result = matcher(input_dict)
            kpts0 = result.get("keypoints0")
            kpts1 = result.get("keypoints1")
            if kpts0 is not None and kpts1 is not None:
                n_matches = kpts0.shape[1]
                h0, w0 = tensors[i].shape[-2:]
                h1, w1 = tensors[j].shape[-2:]
                diag = np.sqrt(h0 * w0 + h1 * w1) / 2
                score = float(n_matches / max(diag / 10, 1.0))
                sim[i, j] = score
                sim[j, i] = score
        except Exception as e:
            logger.debug("  [%s] Match failed (%d, %d): %s", backend_name, i, j, e)

        if (pair_idx + 1) % 5000 == 0:
            logger.info("  [%s] Matched: %d / %d pairs", backend_name, pair_idx + 1, total_pairs)

    del matcher
    torch.cuda.empty_cache()
    return sim


# ── Top-K candidate pair pre-filtering via DINOv2 embeddings ──────────────────

def compute_candidate_pairs(
    image_paths: list[str],
    topk: int,
    device: str,
    cache_path: Path | None = None,
) -> list[tuple[int, int]]:
    """Use DINOv2 embeddings to find the top-K most similar pairs per image.

    This dramatically reduces the number of LightGlue matching calls from
    O(n²) to O(n * topk).
    """
    emb_cache = cache_path.parent / (cache_path.stem + "_dino_embs.npy") if cache_path else None

    if emb_cache is not None and emb_cache.exists():
        logger.info("  Loading cached DINOv2 embeddings for pre-filtering...")
        embs = np.load(emb_cache)
    else:
        logger.info("  Computing DINOv2 embeddings for top-K pre-filtering...")
        embs = _extract_dino_embeddings(image_paths, device)
        if emb_cache is not None:
            emb_cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(emb_cache, embs)

    # Cosine similarity
    from numpy.linalg import norm
    norms = norm(embs, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-8, None)
    embs_normed = embs / norms
    sim = embs_normed @ embs_normed.T

    # Top-K per row (excluding self)
    n = len(image_paths)
    pair_set = set()
    for i in range(n):
        sims_i = sim[i].copy()
        sims_i[i] = -1  # exclude self
        topk_idx = np.argsort(sims_i)[-topk:]
        for j in topk_idx:
            a, b = min(i, j), max(i, j)
            pair_set.add((a, b))

    pairs = sorted(pair_set)
    logger.info("  Top-%d pre-filter: %d candidate pairs (full would be %d)",
                topk, len(pairs), n * (n - 1) // 2)
    return pairs


def _extract_dino_embeddings(image_paths: list[str], device: str) -> np.ndarray:
    """Quick DINOv2 CLS-token embeddings for pre-filtering."""
    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False)
    dino = dino.eval().to(device)

    import torchvision.transforms as T
    transform = T.Compose([
        T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    embs = []
    for i, path in enumerate(image_paths):
        try:
            img = Image.open(path).convert("RGB")
            tensor = transform(img).unsqueeze(0).to(device)
            with torch.no_grad():
                emb = dino(tensor)
            embs.append(emb.cpu().numpy().flatten())
        except Exception:
            embs.append(np.zeros(384))  # vits14 dim
        if (i + 1) % 200 == 0:
            logger.info("  DINOv2 embeddings: %d / %d", i + 1, len(image_paths))

    del dino
    torch.cuda.empty_cache()
    return np.array(embs, dtype=np.float32)


# ── Ensemble fusion ───────────────────────────────────────────────────────────

def normalize_sim(sim: np.ndarray) -> np.ndarray:
    """Min-max normalize a similarity matrix to [0, 1]."""
    diag = np.diag(sim).copy()
    np.fill_diagonal(sim, 0)
    vmin, vmax = sim.min(), sim.max()
    if vmax > vmin:
        sim = (sim - vmin) / (vmax - vmin)
    np.fill_diagonal(sim, 1.0)
    return sim


def ensemble_similarities(sims: list[np.ndarray]) -> np.ndarray:
    """Average normalized similarity matrices from multiple backends."""
    normed = [normalize_sim(s.copy()) for s in sims]
    return np.mean(normed, axis=0)


# ── Clustering ────────────────────────────────────────────────────────────────

def cluster_species(
    sim: np.ndarray,
    min_k: int = 2,
    max_k: int | None = None,
) -> np.ndarray:
    """Agglomerative clustering with two-phase silhouette-based k selection.

    Phase 1: coarse search with step=10 over [min_k, max_k].
    Phase 2: fine search ±10 around the best coarse k.
    """
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import silhouette_score

    n = sim.shape[0]
    if max_k is None:
        max_k = min(n // 2, 500)
    max_k = min(max_k, n - 1)
    max_k = max(max_k, min_k + 1)

    dist = 1.0 - np.clip(sim, 0, 1)
    np.fill_diagonal(dist, 0)

    def _try_k(k: int) -> tuple[float, np.ndarray | None]:
        try:
            clust = AgglomerativeClustering(
                n_clusters=k,
                metric="precomputed",
                linkage="average",
            )
            labels = clust.fit_predict(dist)
            if len(set(labels)) < 2:
                return -1.0, None
            score = silhouette_score(dist, labels, metric="precomputed")
            return score, labels
        except Exception:
            return -1.0, None

    # Phase 1: coarse search (step=10)
    coarse_step = max(1, (max_k - min_k) // 50)  # ~50 evaluations max
    coarse_ks = list(range(min_k, max_k + 1, coarse_step))
    if coarse_ks[-1] != max_k:
        coarse_ks.append(max_k)

    best_score = -1.0
    best_labels = np.zeros(n, dtype=int)
    best_k = min_k

    for k in coarse_ks:
        score, labels = _try_k(k)
        if score > best_score:
            best_score = score
            best_labels = labels
            best_k = k

    logger.info("  Clustering coarse: best k=%d (silhouette=%.4f)", best_k, best_score)

    # Phase 2: fine search around best coarse k
    fine_lo = max(min_k, best_k - coarse_step)
    fine_hi = min(max_k, best_k + coarse_step)
    for k in range(fine_lo, fine_hi + 1):
        if k in coarse_ks:
            continue
        score, labels = _try_k(k)
        if score > best_score:
            best_score = score
            best_labels = labels
            best_k = k

    logger.info("  Clustering final: best k=%d (silhouette=%.4f)", best_k, best_score)
    return best_labels


# ── Color normalization (reuse from lynx pipeline) ────────────────────────────

def apply_color_normalization(
    image_paths: list[str],
    output_dir: Path,
    clahe_clip: float = 3.0,
    target_luminance: float = 128.0,
    luminance_threshold: float = 60.0,
) -> list[str]:
    """Apply nighttime color normalization. Returns updated paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    new_paths = []
    n_enhanced = 0

    for path in image_paths:
        stem = Path(path).stem
        ext = Path(path).suffix
        out_path = output_dir / f"{stem}{ext}"

        if out_path.exists():
            new_paths.append(str(out_path))
            n_enhanced += 1
            continue

        img = cv2.imread(path)
        if img is None:
            new_paths.append(path)
            continue

        # Check if nighttime (low luminance)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        mean_l = lab[:, :, 0].mean()

        if mean_l < luminance_threshold:
            # Apply CLAHE
            clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])

            # Brightness normalization
            current_mean = lab[:, :, 0].mean()
            if current_mean > 0:
                scale = target_luminance / current_mean
                lab[:, :, 0] = np.clip(lab[:, :, 0] * scale, 0, 255).astype(np.uint8)

            img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

            # Gray-world white balance
            avg_b, avg_g, avg_r = [img[:, :, c].mean() for c in range(3)]
            avg_all = (avg_b + avg_g + avg_r) / 3
            if avg_b > 0 and avg_g > 0 and avg_r > 0:
                img[:, :, 0] = np.clip(img[:, :, 0] * (avg_all / avg_b), 0, 255).astype(np.uint8)
                img[:, :, 1] = np.clip(img[:, :, 1] * (avg_all / avg_g), 0, 255).astype(np.uint8)
                img[:, :, 2] = np.clip(img[:, :, 2] * (avg_all / avg_r), 0, 255).astype(np.uint8)

            n_enhanced += 1

        cv2.imwrite(str(out_path), img)
        new_paths.append(str(out_path))

    logger.info("  Color normalization: %d / %d nighttime-enhanced", n_enhanced, len(image_paths))
    return new_paths


# ── Main pipeline ─────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Multi-descriptor LightGlue ensemble")
    p.add_argument("--data-dir", required=True, help="Path to AnimalCLEF2026 data")
    p.add_argument("--output-dir", required=True, help="Output directory")
    p.add_argument("--cache-dir", default=None, help="Cache directory for features")
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-keypoints", type=int, default=2048)
    p.add_argument("--max-image-size", type=int, default=1024,
                    help="Resize images so longest side <= this")
    p.add_argument(
        "--backends", nargs="+",
        default=["disk", "sift", "superpoint", "aliked"],
        help="LightGlue descriptor backends to use",
    )
    p.add_argument(
        "--datasets", nargs="*", default=None,
        help="Only process these datasets (e.g. LynxID2025). Default: all.",
    )
    p.add_argument(
        "--color-norm-species", nargs="*", default=[],
        help="Species to apply color normalization (e.g. lynx)",
    )
    p.add_argument("--clahe-clip", type=float, default=3.0)
    p.add_argument("--target-luminance", type=float, default=128.0)
    p.add_argument("--luminance-threshold", type=float, default=60.0)
    p.add_argument(
        "--eval-only", action="store_true",
        help="Only evaluate on training set (don't produce test submission)",
    )
    p.add_argument(
        "--topk-candidates", type=int, default=0,
        help="If > 0, only match top-K most similar pairs per image "
             "(pre-filtered by a fast DINOv2 embedding). 0 = match all pairs.",
    )
    return p.parse_args()


def load_metadata(data_dir: Path):
    """Load metadata.csv and return train/test DataFrames."""
    import csv

    rows = []
    with open(data_dir / "metadata.csv", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    train_rows = [r for r in rows if r["split"] == "train"]
    test_rows = [r for r in rows if r["split"] == "test"]
    return train_rows, test_rows


def main():
    args = parse_args()
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cache_dir = Path(args.cache_dir) if args.cache_dir else output_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()

    # Load metadata
    logger.info("Loading metadata...")
    train_rows, test_rows = load_metadata(data_dir)
    logger.info("Train: %d images, Test: %d images", len(train_rows), len(test_rows))

    # Group by dataset (species proxy)
    from collections import defaultdict
    train_by_dataset = defaultdict(list)
    for r in train_rows:
        train_by_dataset[r["dataset"]].append(r)

    test_by_dataset = defaultdict(list)
    for r in test_rows:
        test_by_dataset[r["dataset"]].append(r)

    all_datasets = sorted(set(list(train_by_dataset.keys()) + list(test_by_dataset.keys())))

    # Filter to requested datasets if specified
    if args.datasets:
        all_datasets = [d for d in all_datasets if d in args.datasets]

    logger.info("Datasets: %s", all_datasets)

    # Process each dataset/species independently
    all_train_results = {}  # dataset -> (labels_pred, labels_true)
    all_test_clusters = {}  # image_id -> cluster_label

    for dataset in all_datasets:
        logger.info("=" * 60)
        logger.info("Processing dataset: %s", dataset)
        logger.info("=" * 60)

        train_items = train_by_dataset.get(dataset, [])
        test_items = test_by_dataset.get(dataset, [])

        # Combine train + test for matching (we need to cluster test too)
        all_items = train_items + test_items
        if not all_items:
            continue

        species = all_items[0].get("species", "")
        image_paths = [str(data_dir / r["path"]) for r in all_items]
        n = len(image_paths)
        logger.info("  %d images (%d train, %d test), species=%s",
                     n, len(train_items), len(test_items), species)

        # Color normalization for specified species
        if species in args.color_norm_species or dataset in args.color_norm_species:
            logger.info("  Applying color normalization for %s...", species or dataset)
            cn_dir = cache_dir / f"color_norm_{dataset}"
            image_paths = apply_color_normalization(
                image_paths, cn_dir,
                clahe_clip=args.clahe_clip,
                target_luminance=args.target_luminance,
                luminance_threshold=args.luminance_threshold,
            )

        # Pre-filter candidate pairs if topk requested
        candidate_pairs = None
        if args.topk_candidates > 0:
            logger.info("  Computing top-%d candidate pairs...", args.topk_candidates)
            cp_cache = cache_dir / f"{dataset}_candidates.npy"
            candidate_pairs = compute_candidate_pairs(
                image_paths, args.topk_candidates, args.device,
                cache_path=cp_cache,
            )

        # Run each backend
        backend_sims = []
        for backend in args.backends:
            logger.info("  Backend: %s", backend)
            bp = cache_dir / f"{dataset}_{backend}_sim.npy"
            sim = compute_pairwise_matches_integrated(
                image_paths, backend, args.device,
                cache_path=bp,
                max_keypoints=args.max_keypoints,
                candidate_pairs=candidate_pairs,
            )
            backend_sims.append(sim)

        # Ensemble
        logger.info("  Ensembling %d backends...", len(backend_sims))
        sim_ensemble = ensemble_similarities(backend_sims)

        # Cluster
        logger.info("  Clustering %d images...", n)
        labels_pred = cluster_species(sim_ensemble)

        # Store results
        # Train portion: evaluate
        n_train = len(train_items)
        if n_train > 0:
            train_pred = labels_pred[:n_train]
            train_true = [r["identity"] for r in train_items]
            all_train_results[dataset] = (train_pred, train_true)

        # Test portion: build submission
        for idx, item in enumerate(test_items):
            cluster_id = labels_pred[n_train + idx]
            all_test_clusters[int(item["image_id"])] = f"cluster_{dataset}_{cluster_id}"

    # ── Evaluation on training set ────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("EVALUATION (Training Set)")
    logger.info("=" * 60)

    from sklearn.metrics import adjusted_rand_score

    per_species_ari = {}
    for dataset, (pred, true) in sorted(all_train_results.items()):
        ari = adjusted_rand_score(true, pred)
        per_species_ari[dataset] = ari
        n_true = len(set(true))
        n_pred = len(set(pred))
        logger.info("  %s: ARI=%.4f (true_k=%d, pred_k=%d, n=%d)",
                     dataset, ari, n_true, n_pred, len(pred))

    if per_species_ari:
        mean_ari = np.mean(list(per_species_ari.values()))
        logger.info("  ─────────────────────────────────")
        logger.info("  Mean ARI across species: %.4f", mean_ari)
        logger.info("  Per-species: %s",
                     {k: f"{v:.4f}" for k, v in per_species_ari.items()})

    # ── Generate submission ───────────────────────────────────────────────
    if not args.eval_only:
        sub_path = output_dir / "submission.csv"
        with open(sub_path, "w") as f:
            f.write("image_id,cluster\n")
            for img_id in sorted(all_test_clusters.keys()):
                f.write(f"{img_id},{all_test_clusters[img_id]}\n")
        logger.info("Submission saved to %s (%d entries)", sub_path, len(all_test_clusters))

    elapsed = time.time() - t0
    logger.info("Total elapsed: %.1f seconds (%.1f minutes)", elapsed, elapsed / 60)


if __name__ == "__main__":
    main()
