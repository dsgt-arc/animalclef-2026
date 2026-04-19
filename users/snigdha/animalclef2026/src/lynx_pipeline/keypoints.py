"""
Lynx Pipeline — Step 3: Keypoint Extraction + Mask Filtering.

Extract DISK keypoints, discard those outside the eroded foreground
mask, then match pairs with LightGlue to produce a keypoint-based
similarity score per image pair.
"""
import logging
from pathlib import Path

import cv2
import numpy as np
import torch

from .config import PipelineConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# DISK extraction  (one image → keypoints + descriptors)
# ---------------------------------------------------------------------------

def _load_disk(cfg: PipelineConfig):
    """Load DISK via kornia (ships pretrained weights)."""
    from kornia.feature import DISK

    disk = DISK.from_pretrained("depth").eval()
    return disk


def _img_to_rgb_tensor(img_bgr: np.ndarray, device: str) -> torch.Tensor:
    """Convert HWC uint8 BGR image to 1×3×H×W float32 RGB tensor."""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(rgb).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    return t.to(device)


_DISK_MAX_SIDE = 1024  # resize large images to fit V100 16 GB


def _empty_kp_result(image_size: tuple[int, int] = (1024, 1024)) -> dict:
    return {
        "keypoints": np.zeros((0, 2), dtype=np.float32),
        "descriptors": np.zeros((0, 128), dtype=np.float32),
        "scores": np.zeros((0,), dtype=np.float32),
        "image_size": image_size,  # (width, height)
        "n_raw": 0,
        "n_filtered": 0,
    }


def extract_keypoints_single(
    img_bgr: np.ndarray,
    mask_eroded: np.ndarray,
    disk_model,
    device: str,
    cfg: PipelineConfig,
) -> dict:
    """Extract DISK keypoints and filter to eroded mask.

    Returns dict with:
        keypoints: (N, 2) float32 array (x, y)
        descriptors: (N, 128) float32 array
        scores: (N,) float32 array
        n_raw: int  (before mask filter)
        n_filtered: int  (after mask filter)
    """
    # Resize large images to avoid OOM in DISK's U-Net
    h_img, w_img = img_bgr.shape[:2]
    scale = 1.0
    if max(h_img, w_img) > _DISK_MAX_SIDE:
        scale = _DISK_MAX_SIDE / max(h_img, w_img)
        new_w, new_h = int(w_img * scale), int(h_img * scale)
        img_bgr = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)

    t = _img_to_rgb_tensor(img_bgr, device)
    # Pad to multiple of 16 for DISK U-Net
    _, _, h_orig, w_orig = t.shape
    pad_h = (16 - h_orig % 16) % 16
    pad_w = (16 - w_orig % 16) % 16
    if pad_h > 0 or pad_w > 0:
        t = torch.nn.functional.pad(t, (0, pad_w, 0, pad_h))

    try:
        with torch.no_grad():
            features_list = disk_model(t, n=cfg.disk_max_keypoints)
    except torch.cuda.OutOfMemoryError:
        logger.warning("DISK OOM — skipping keypoints for this image")
        torch.cuda.empty_cache()
        return _empty_kp_result(image_size=(w_img, h_img))

    feat = features_list[0]
    kp = feat.keypoints.cpu().numpy()              # (K, 2)  x, y
    desc = feat.descriptors.cpu().numpy()           # (K, 128)
    scores = feat.detection_scores.cpu().numpy()    # (K,)

    # Scale keypoints back to original image coordinates
    if scale != 1.0:
        kp = kp / scale

    n_raw = len(kp)

    # Filter: keep only keypoints inside the eroded mask
    h, w = mask_eroded.shape[:2]
    keep = []
    for i, (x, y) in enumerate(kp):
        ix, iy = int(round(x)), int(round(y))
        if 0 <= ix < w and 0 <= iy < h and mask_eroded[iy, ix] > 0:
            keep.append(i)
    keep = np.array(keep, dtype=int)
    n_filtered = len(keep)

    if len(keep) > 0:
        kp = kp[keep]
        desc = desc[keep]
        scores = scores[keep]
    else:
        kp = np.zeros((0, 2), dtype=np.float32)
        desc = np.zeros((0, 128), dtype=np.float32)
        scores = np.zeros((0,), dtype=np.float32)

    return {
        "keypoints": kp,
        "descriptors": desc,
        "scores": scores,
        "image_size": (w_img, h_img),  # original (width, height) before resize
        "n_raw": n_raw,
        "n_filtered": n_filtered,
    }


def extract_all_keypoints(
    image_paths: list[str],
    masks_eroded: list[np.ndarray],
    cfg: PipelineConfig,
    cache_path: Path | None = None,
) -> list[dict]:
    """Extract and filter keypoints for all images."""
    # Check cache
    if cache_path is not None and Path(cache_path).exists():
        logger.info("Loading cached keypoints from %s", cache_path)
        data = np.load(cache_path, allow_pickle=True)
        return list(data["kp_data"])

    disk_model = _load_disk(cfg).to(cfg.device)
    results = []
    total_raw = 0
    total_filtered = 0

    for i, (p, mask) in enumerate(zip(image_paths, masks_eroded)):
        img = cv2.imread(p)
        if img is None:
            logger.warning("Cannot read %s — producing empty keypoints", p)
            results.append(_empty_kp_result())
            continue

        r = extract_keypoints_single(img, mask, disk_model, cfg.device, cfg)
        results.append(r)
        total_raw += r["n_raw"]
        total_filtered += r["n_filtered"]

        if (i + 1) % 100 == 0:
            logger.info("  Keypoints: %d / %d", i + 1, len(image_paths))

    logger.info(
        "Keypoint extraction done: %d raw → %d after mask filter (%.1f%% kept)",
        total_raw, total_filtered,
        100.0 * total_filtered / max(total_raw, 1),
    )

    # Save cache (non-fatal — don't crash the pipeline on disk issues)
    if cache_path is not None:
        try:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache_path, kp_data=np.array(results, dtype=object))
            logger.info("Saved keypoint cache to %s", cache_path)
        except OSError as e:
            logger.warning("Could not save keypoint cache: %s", e)

    return results


# ---------------------------------------------------------------------------
# LightGlue matching → pairwise keypoint score matrix
# ---------------------------------------------------------------------------

def _load_lightglue(cfg: PipelineConfig):
    """Load LightGlue matcher for DISK features."""
    from kornia.feature import LightGlue

    lg = LightGlue("disk", filter_threshold=cfg.lightglue_match_threshold).eval()
    return lg


def match_pair(
    kp_data_i: dict,
    kp_data_j: dict,
    lg_model,
    device: str,
    cfg: PipelineConfig,
) -> float:
    """Match two sets of keypoints with LightGlue, return a similarity score.

    Score = (number of mutual matches) / min(n_kp_i, n_kp_j).
    Returns 0 if either image has < 3 keypoints.
    """
    kp_i = kp_data_i["keypoints"]
    kp_j = kp_data_j["keypoints"]
    if len(kp_i) < 3 or len(kp_j) < 3:
        return 0.0

    desc_i = kp_data_i["descriptors"]
    desc_j = kp_data_j["descriptors"]

    # LightGlue expects dict with "keypoints" (B, N, 2), "descriptors" (B, N, D),
    # and "image_size" (B, 2) as (width, height) for keypoint normalisation.
    size_i = torch.tensor(kp_data_i["image_size"], dtype=torch.long, device=device).unsqueeze(0)
    size_j = torch.tensor(kp_data_j["image_size"], dtype=torch.long, device=device).unsqueeze(0)
    data_i = {
        "keypoints": torch.from_numpy(kp_i).unsqueeze(0).to(device),
        "descriptors": torch.from_numpy(desc_i).unsqueeze(0).to(device),
        "image_size": size_i,
    }
    data_j = {
        "keypoints": torch.from_numpy(kp_j).unsqueeze(0).to(device),
        "descriptors": torch.from_numpy(desc_j).unsqueeze(0).to(device),
        "image_size": size_j,
    }

    with torch.no_grad():
        result = lg_model({"image0": data_i, "image1": data_j})

    # result["matches"] is List[Tensor(Si, 2)], result["matches0"] is [B x M]
    if "matches" in result:
        matches = result["matches"]
        if isinstance(matches, list):
            n_matches = matches[0].shape[0] if len(matches) > 0 else 0
        else:
            n_matches = matches.shape[1]
    elif "matches0" in result:
        n_matches = int((result["matches0"][0] >= 0).sum().item())
    else:
        n_matches = 0

    if n_matches < cfg.keypoint_min_matches:
        return 0.0

    denom = max(np.sqrt(len(kp_i) * len(kp_j)), 1.0)
    return float(n_matches / denom)


def compute_keypoint_similarity_matrix(
    kp_data_list: list[dict],
    cfg: PipelineConfig,
    candidate_pairs: list[tuple[int, int]] | None = None,
) -> np.ndarray:
    """Compute N×N pairwise keypoint similarity matrix.

    If *candidate_pairs* is provided, only those (i, j) pairs are matched
    with LightGlue — all others get score 0.  This avoids the O(N²)
    bottleneck by using embedding pre-filtering.
    """
    n = len(kp_data_list)
    sim = np.zeros((n, n), dtype=np.float32)
    np.fill_diagonal(sim, 1.0)

    if candidate_pairs is None:
        # Fallback: all pairs
        candidate_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]

    lg_model = _load_lightglue(cfg).to(cfg.device)
    total_pairs = len(candidate_pairs)
    logger.info("LightGlue matching %d candidate pairs (of %d possible)",
                total_pairs, n * (n - 1) // 2)

    for done, (i, j) in enumerate(candidate_pairs):
        s = match_pair(kp_data_list[i], kp_data_list[j], lg_model, cfg.device, cfg)
        sim[i, j] = s
        sim[j, i] = s
        if (done + 1) % 500 == 0:
            logger.info("  LightGlue matching: %d / %d pairs", done + 1, total_pairs)

    logger.info("Keypoint similarity matrix computed (%d × %d, %d pairs matched)",
                n, n, total_pairs)
    return sim


def get_topk_candidate_pairs(
    sim_emb: np.ndarray,
    k: int = 50,
) -> list[tuple[int, int]]:
    """Return (i, j) pairs where j is in top-k most similar to i by embedding.

    This pre-filters the O(N²) space down to O(N*k) pairs.
    """
    n = sim_emb.shape[0]
    pairs_set: set[tuple[int, int]] = set()
    for i in range(n):
        row = sim_emb[i].copy()
        row[i] = -1.0  # exclude self
        topk_idx = np.argpartition(row, -k)[-k:]
        for j in topk_idx:
            a, b = min(i, j), max(i, j)
            pairs_set.add((a, b))
    return sorted(pairs_set)
