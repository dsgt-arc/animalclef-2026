from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha1
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import Delaunay
from scipy.spatial.distance import pdist
import torch

from ..config import SalamanderSpotConfig


@dataclass
class SpotArtifactsBundle:
    """Spot artifacts aligned with metadata row order."""

    body_masks_clean: list[np.ndarray]
    body_local_masks_square: list[np.ndarray]
    spot_masks_clean: list[np.ndarray]
    local_masks_square: list[np.ndarray]
    constellation_desc: np.ndarray
    delaunay_desc: np.ndarray


def _move_batch_to_device(batch, device: torch.device):
    if hasattr(batch, "to"):
        return batch.to(device)
    for k, v in list(batch.items()):
        if hasattr(v, "to"):
            batch[k] = v.to(device)
    return batch


def _odd_kernel_size(value: int, fallback: int) -> int:
    k = int(value)
    if k <= 0:
        k = int(fallback)
    if k % 2 == 0:
        k += 1
    return max(1, k)


def _largest_component(mask_u8: np.ndarray) -> np.ndarray:
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if n_labels <= 1:
        return np.zeros_like(mask_u8)
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == best, 255, 0).astype(np.uint8)


def _clean_binary_mask(
    mask_u8: np.ndarray,
    *,
    open_kernel_size: int,
    close_kernel_size: int,
    blur_sigma: float,
    largest_only: bool,
) -> np.ndarray:
    mask = np.where(mask_u8 > 127, 255, 0).astype(np.uint8)
    open_k = _odd_kernel_size(open_kernel_size, fallback=3)
    close_k = _odd_kernel_size(close_kernel_size, fallback=5)
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)
    if largest_only:
        mask = _largest_component(mask)

    sigma = float(max(0.0, blur_sigma))
    if sigma > 0.0:
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma)
        mask = np.where(mask > 127, 255, 0).astype(np.uint8)
    return mask


def _to_binary_mask_list(raw_masks, h: int, w: int) -> list[np.ndarray]:
    if raw_masks is None:
        return []
    if isinstance(raw_masks, (list, tuple)):
        items = list(raw_masks)
    elif hasattr(raw_masks, "shape") and len(raw_masks.shape) >= 3:
        try:
            items = [raw_masks[i] for i in range(int(raw_masks.shape[0]))]
        except Exception:
            items = [raw_masks]
    else:
        items = [raw_masks]

    out: list[np.ndarray] = []
    for raw in items:
        if hasattr(raw, "detach"):
            arr = raw.detach().cpu().numpy()
        else:
            arr = np.asarray(raw)
        arr = np.squeeze(arr)
        if arr.shape != (h, w):
            arr = cv2.resize(arr.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
        out.append(np.where(arr > 0.0, 255, 0).astype(np.uint8))
    return out


class Sam3PromptSegmenter:
    """Lightweight SAM3 prompt segmenter for salamander body/spot masks."""

    def __init__(self, *, model_id: str, device: torch.device):
        from transformers import Sam3Model, Sam3Processor

        self.device = torch.device(device)
        self.processor = Sam3Processor.from_pretrained(model_id, trust_remote_code=True)
        self.model = Sam3Model.from_pretrained(model_id, trust_remote_code=True).to(self.device)
        self.model.eval()

    def infer_mask(
        self,
        *,
        image: Image.Image,
        prompt: str,
        instance_threshold: float,
        mask_threshold: float,
        open_kernel: int,
        close_kernel: int,
        blur_sigma: float,
        largest_only: bool,
    ) -> np.ndarray:
        h, w = int(image.height), int(image.width)
        with torch.inference_mode():
            inputs = self.processor(images=image, text=str(prompt), return_tensors="pt")
            inputs = _move_batch_to_device(inputs, self.device)
            outputs = self.model(**inputs)

        target_sizes = inputs.get("original_sizes")
        if hasattr(target_sizes, "tolist"):
            target_sizes = target_sizes.tolist()
        else:
            target_sizes = [[h, w]]

        processed = self.processor.post_process_instance_segmentation(
            outputs=outputs,
            threshold=float(instance_threshold),
            mask_threshold=float(mask_threshold),
            target_sizes=target_sizes,
        )
        if not processed or processed[0] is None:
            return np.zeros((h, w), dtype=np.uint8)

        masks = processed[0].get("masks", [])
        mask_list = _to_binary_mask_list(masks, h=h, w=w)
        if not mask_list:
            return np.zeros((h, w), dtype=np.uint8)

        merged = np.zeros((h, w), dtype=np.uint8)
        for m in mask_list:
            merged = np.maximum(merged, m)
        return _clean_binary_mask(
            merged,
            open_kernel_size=int(open_kernel),
            close_kernel_size=int(close_kernel),
            blur_sigma=float(blur_sigma),
            largest_only=bool(largest_only),
        )


def _extract_spot_components(
    *,
    spot_mask_raw: np.ndarray,
    body_mask: np.ndarray,
    cfg: SalamanderSpotConfig,
) -> tuple[np.ndarray, list[np.ndarray]]:
    body_gate = np.where((spot_mask_raw > 0) & (body_mask > 0), 255, 0).astype(np.uint8)
    mask = _clean_binary_mask(
        body_gate,
        open_kernel_size=int(cfg.spot_open_kernel),
        close_kernel_size=int(cfg.spot_close_kernel),
        blur_sigma=float(cfg.spot_blur_sigma),
        largest_only=False,
    )

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    body_area = float(max(1, np.count_nonzero(body_mask)))
    min_area = float(cfg.spot_min_area_ratio) * body_area
    max_area = float(cfg.spot_max_area_ratio) * body_area

    items: list[tuple[float, np.ndarray]] = []
    for lab in range(1, n_labels):
        area = float(stats[lab, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue
        comp = np.where(labels == lab, 255, 0).astype(np.uint8)
        items.append((area, comp))

    items.sort(key=lambda t: t[0], reverse=True)
    max_count = int(cfg.spot_max_count)
    if max_count > 0:
        items = items[:max_count]

    spot_masks = [t[1] for t in items]
    clean_union = np.zeros_like(mask)
    for sm in spot_masks:
        clean_union = np.maximum(clean_union, sm)
    clean_union = np.where(body_mask > 0, clean_union, 0).astype(np.uint8)
    return clean_union, spot_masks


def _spot_shape_features(mask_u8: np.ndarray) -> dict[str, float]:
    ys, xs = np.where(mask_u8 > 0)
    if len(xs) == 0:
        return {
            "centroid_x": 0.0,
            "centroid_y": 0.0,
            "area": 0.0,
            "circularity": 0.0,
            "eccentricity": 0.0,
        }
    area = float(len(xs))
    cx = float(xs.mean())
    cy = float(ys.mean())

    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    perim = float(cv2.arcLength(contours[0], True)) if contours else 0.0
    circularity = float(4.0 * math.pi * area / (perim * perim)) if perim > 1e-6 else 0.0

    pts = np.stack([xs.astype(np.float32), ys.astype(np.float32)], axis=1)
    pts_center = pts - np.array([[cx, cy]], dtype=np.float32)
    if len(pts_center) < 5:
        return {
            "centroid_x": cx,
            "centroid_y": cy,
            "area": area,
            "circularity": circularity,
            "eccentricity": 0.0,
        }

    cov = np.cov(pts_center.T) if len(pts_center) >= 2 else np.eye(2, dtype=np.float32)
    eigvals, _ = np.linalg.eigh(cov)
    eigvals = np.sort(eigvals)[::-1]
    major = float(max(1e-6, eigvals[0]))
    minor = float(max(1e-6, eigvals[1] if len(eigvals) > 1 else 1e-6))
    eccentricity = float(math.sqrt(max(0.0, 1.0 - (minor / major))))
    return {
        "centroid_x": cx,
        "centroid_y": cy,
        "area": area,
        "circularity": circularity,
        "eccentricity": eccentricity,
    }


def _body_axis(mask_u8: np.ndarray, orientation_hint: str | None = None) -> tuple[np.ndarray, float, float]:
    ys, xs = np.where(mask_u8 > 0)
    if len(xs) < 2:
        return np.array([0.0, 0.0], dtype=np.float32), 0.0, 1.0
    cx = float(xs.mean())
    cy = float(ys.mean())
    pts = np.stack([xs.astype(np.float32), ys.astype(np.float32)], axis=1)
    pts_center = pts - np.array([[cx, cy]], dtype=np.float32)
    cov = np.cov(pts_center.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    v = eigvecs[:, 0]

    hint = (orientation_hint or "").strip().lower()
    hint_vec_map = {
        "right": np.array([1.0, 0.0], dtype=np.float32),
        "left": np.array([-1.0, 0.0], dtype=np.float32),
        "top": np.array([0.0, -1.0], dtype=np.float32),
        "bottom": np.array([0.0, 1.0], dtype=np.float32),
    }
    if hint in hint_vec_map:
        hvec = hint_vec_map[hint]
        if float(np.dot(v, hvec)) < 0.0:
            v = -v

    angle = float(math.atan2(v[1], v[0]))
    scale = float(max(1.0, math.sqrt(max(1e-6, eigvals[0]))))
    return np.array([cx, cy], dtype=np.float32), angle, scale


def _quantile_vector(values: np.ndarray, dim: int) -> np.ndarray:
    out = np.zeros((int(dim),), dtype=np.float32)
    if values.size == 0:
        return out
    q = np.linspace(0.0, 1.0, int(dim), dtype=np.float32)
    try:
        sampled = np.quantile(values.astype(np.float32), q, method="linear")
    except TypeError:
        sampled = np.quantile(values.astype(np.float32), q, interpolation="linear")
    out[:] = sampled.astype(np.float32)
    return out


def _l2norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n <= 1e-9:
        return np.zeros_like(v, dtype=np.float32)
    return (v / n).astype(np.float32)


def _geometry_descriptor_blocks(
    spot_feats: list[dict[str, float]],
    body_mask: np.ndarray,
    orientation_hint: str | None,
    *,
    pair_dim: int,
    edge_dim: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(spot_feats)
    center, angle, scale = _body_axis(body_mask, orientation_hint=orientation_hint)
    c, s = math.cos(-angle), math.sin(-angle)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)

    if n > 0:
        centroids = np.array([[f["centroid_x"], f["centroid_y"]] for f in spot_feats], dtype=np.float32)
        norm_xy = ((centroids - center[None, :]) / float(scale)) @ rot.T
    else:
        norm_xy = np.zeros((0, 2), dtype=np.float32)

    pair_vec = np.zeros((int(pair_dim),), dtype=np.float32)
    if len(norm_xy) >= 2:
        d = np.sort(pdist(norm_xy, metric="euclidean").astype(np.float32))
        pair_vec = _quantile_vector(d, dim=int(pair_dim))

    edge_vec = np.zeros((int(edge_dim),), dtype=np.float32)
    if len(norm_xy) >= 3:
        try:
            tri = Delaunay(norm_xy)
            edge_set: set[tuple[int, int]] = set()
            for simplex in tri.simplices:
                a, b, c_idx = int(simplex[0]), int(simplex[1]), int(simplex[2])
                for u, v in [(a, b), (b, c_idx), (c_idx, a)]:
                    if u > v:
                        u, v = v, u
                    edge_set.add((u, v))
            edges = np.sort(
                np.asarray(
                    [np.linalg.norm(norm_xy[u] - norm_xy[v]) for (u, v) in edge_set],
                    dtype=np.float32,
                )
            )
            edge_vec = _quantile_vector(edges, dim=int(edge_dim))
        except Exception:
            pass

    body_area = float(max(1, np.count_nonzero(body_mask)))
    if n > 0:
        areas = np.array([float(f["area"]) / body_area for f in spot_feats], dtype=np.float32)
        circs = np.array([float(f["circularity"]) for f in spot_feats], dtype=np.float32)
        eccs = np.array([float(f["eccentricity"]) for f in spot_feats], dtype=np.float32)
        summary = np.array(
            [
                float(math.log1p(float(n))),
                float(areas.mean()),
                float(areas.std()),
                float(circs.mean()),
                float(circs.std()),
                float(eccs.mean()),
                float(eccs.std()),
            ],
            dtype=np.float32,
        )
    else:
        summary = np.zeros((7,), dtype=np.float32)
    return _l2norm(summary), _l2norm(pair_vec), _l2norm(edge_vec)


def _resize_long_edge_keep_aspect(mask: np.ndarray, long_edge: int) -> np.ndarray:
    h, w = int(mask.shape[0]), int(mask.shape[1])
    cur = max(h, w)
    if cur <= 0 or cur == int(long_edge):
        return mask
    scale = float(long_edge) / float(cur)
    new_w = max(1, int(round(float(w) * scale)))
    new_h = max(1, int(round(float(h) * scale)))
    return cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)


def local_mask_square(mask_u8: np.ndarray, long_edge: int) -> np.ndarray:
    resized = _resize_long_edge_keep_aspect(mask_u8.astype(np.uint8), long_edge=int(long_edge))
    h, w = int(resized.shape[0]), int(resized.shape[1])
    side = int(max(h, w, int(long_edge)))
    out = np.zeros((side, side), dtype=np.uint8)
    y0 = (side - h) // 2
    x0 = (side - w) // 2
    out[y0 : y0 + h, x0 : x0 + w] = np.where(resized > 0, 255, 0).astype(np.uint8)
    if side != int(long_edge):
        out = cv2.resize(out, (int(long_edge), int(long_edge)), interpolation=cv2.INTER_NEAREST)
    return np.where(out > 0, 255, 0).astype(np.uint8)


def _artifact_profile_hash(cfg: SalamanderSpotConfig, local_long_edge: int) -> str:
    payload = {
        "sam3_model_id": str(cfg.sam3_model_id),
        "body_prompt": str(cfg.body_prompt),
        "spot_prompt": str(cfg.spot_prompt),
        "body_instance_threshold": float(cfg.body_instance_threshold),
        "body_mask_threshold": float(cfg.body_mask_threshold),
        "spot_instance_threshold": float(cfg.spot_instance_threshold),
        "spot_mask_threshold": float(cfg.spot_mask_threshold),
        "body_open_kernel": int(cfg.body_open_kernel),
        "body_close_kernel": int(cfg.body_close_kernel),
        "body_blur_sigma": float(cfg.body_blur_sigma),
        "spot_open_kernel": int(cfg.spot_open_kernel),
        "spot_close_kernel": int(cfg.spot_close_kernel),
        "spot_blur_sigma": float(cfg.spot_blur_sigma),
        "spot_min_area_ratio": float(cfg.spot_min_area_ratio),
        "spot_max_area_ratio": float(cfg.spot_max_area_ratio),
        "spot_max_count": int(cfg.spot_max_count),
        "geom_pair_dim": int(cfg.geom_pair_dim),
        "geom_edge_dim": int(cfg.geom_edge_dim),
        "local_long_edge": int(local_long_edge),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha1(blob).hexdigest()[:16]


def _cache_path(
    *,
    cache_root: Path,
    cache_subdir: str,
    profile_hash: str,
    image_id: str,
) -> Path:
    safe_id = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in str(image_id))
    return cache_root / cache_subdir / profile_hash / f"{safe_id}.npz"


def _load_cached_artifact(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    if not path.exists():
        return None
    try:
        data = np.load(path)
        return (
            np.asarray(data["body_mask_clean"], dtype=np.uint8),
            np.asarray(data["body_local_mask_square"], dtype=np.uint8),
            np.asarray(data["spot_mask_clean"], dtype=np.uint8),
            np.asarray(data["local_mask_square"], dtype=np.uint8),
            np.asarray(data["constellation_desc"], dtype=np.float32),
            np.asarray(data["delaunay_desc"], dtype=np.float32),
        )
    except Exception:
        return None


def _save_cached_artifact(
    path: Path,
    *,
    body_mask_clean: np.ndarray,
    body_local_mask_sq: np.ndarray,
    spot_mask_clean: np.ndarray,
    local_mask_sq: np.ndarray,
    constellation_desc: np.ndarray,
    delaunay_desc: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        body_mask_clean=np.asarray(body_mask_clean, dtype=np.uint8),
        body_local_mask_square=np.asarray(body_local_mask_sq, dtype=np.uint8),
        spot_mask_clean=np.asarray(spot_mask_clean, dtype=np.uint8),
        local_mask_square=np.asarray(local_mask_sq, dtype=np.uint8),
        constellation_desc=np.asarray(constellation_desc, dtype=np.float32),
        delaunay_desc=np.asarray(delaunay_desc, dtype=np.float32),
    )


def _row_image_path(root: str, row) -> Path:
    raw = getattr(row, "path")
    p = Path(str(raw))
    if p.is_absolute():
        return p
    return Path(root) / p


def build_or_load_spot_artifacts(
    meta_df,
    root: str,
    *,
    cfg: SalamanderSpotConfig,
    local_long_edge: int,
    runtime_device: str,
    cache_root: Path,
) -> SpotArtifactsBundle:
    """Build SAM3 spot artifacts for one metadata frame, reusing per-image cache when available."""
    device = torch.device(runtime_device)
    profile_hash = _artifact_profile_hash(cfg, local_long_edge=int(local_long_edge))

    body_masks_clean: list[np.ndarray] = []
    body_local_masks_square: list[np.ndarray] = []
    masks_clean: list[np.ndarray] = []
    local_masks_square: list[np.ndarray] = []
    constellation_desc_list: list[np.ndarray] = []
    delaunay_desc_list: list[np.ndarray] = []

    segmenter: Sam3PromptSegmenter | None = None
    for row in meta_df.itertuples(index=False):
        image_id = str(getattr(row, "image_id"))
        cpath = _cache_path(
            cache_root=cache_root,
            cache_subdir=str(cfg.cache_subdir),
            profile_hash=profile_hash,
            image_id=image_id,
        )
        cached = _load_cached_artifact(cpath) if bool(cfg.cache_enabled) else None
        if cached is not None:
            body_mask_clean, body_local_sq, mask_clean, local_sq, constellation_desc, delaunay_desc = cached
            body_masks_clean.append(body_mask_clean)
            body_local_masks_square.append(body_local_sq)
            masks_clean.append(mask_clean)
            local_masks_square.append(local_sq)
            constellation_desc_list.append(constellation_desc)
            delaunay_desc_list.append(delaunay_desc)
            continue

        image_path = _row_image_path(root, row)
        with Image.open(image_path) as im:
            image = im.convert("RGB")
            rgb = np.asarray(image, dtype=np.uint8)

        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        if segmenter is None:
            segmenter = Sam3PromptSegmenter(model_id=cfg.sam3_model_id, device=device)

        body_mask = segmenter.infer_mask(
            image=image,
            prompt=cfg.body_prompt,
            instance_threshold=float(cfg.body_instance_threshold),
            mask_threshold=float(cfg.body_mask_threshold),
            open_kernel=int(cfg.body_open_kernel),
            close_kernel=int(cfg.body_close_kernel),
            blur_sigma=float(cfg.body_blur_sigma),
            largest_only=True,
        )
        if np.count_nonzero(body_mask) == 0:
            body_mask = np.full((h, w), 255, dtype=np.uint8)
        body_local_sq = local_mask_square(body_mask, long_edge=int(local_long_edge))

        spot_raw = segmenter.infer_mask(
            image=image,
            prompt=cfg.spot_prompt,
            instance_threshold=float(cfg.spot_instance_threshold),
            mask_threshold=float(cfg.spot_mask_threshold),
            open_kernel=int(cfg.spot_open_kernel),
            close_kernel=int(cfg.spot_close_kernel),
            blur_sigma=float(cfg.spot_blur_sigma),
            largest_only=False,
        )
        spot_clean, spot_masks = _extract_spot_components(
            spot_mask_raw=spot_raw,
            body_mask=body_mask,
            cfg=cfg,
        )
        if np.count_nonzero(spot_clean) == 0:
            spot_clean = body_mask

        spot_feats = [_spot_shape_features(sm) for sm in spot_masks]
        orientation_hint = str(getattr(row, "orientation", "")).strip().lower()
        summary_vec, pair_vec, edge_vec = _geometry_descriptor_blocks(
            spot_feats,
            body_mask=body_mask,
            orientation_hint=orientation_hint,
            pair_dim=int(cfg.geom_pair_dim),
            edge_dim=int(cfg.geom_edge_dim),
        )
        constellation_desc = np.concatenate([summary_vec, pair_vec], axis=0).astype(np.float32)
        delaunay_desc = edge_vec.astype(np.float32)
        local_sq = local_mask_square(spot_clean, long_edge=int(local_long_edge))

        body_masks_clean.append(body_mask.astype(np.uint8))
        body_local_masks_square.append(body_local_sq)
        masks_clean.append(spot_clean.astype(np.uint8))
        local_masks_square.append(local_sq)
        constellation_desc_list.append(constellation_desc)
        delaunay_desc_list.append(delaunay_desc)

        if bool(cfg.cache_enabled):
            _save_cached_artifact(
                cpath,
                body_mask_clean=body_mask,
                body_local_mask_sq=body_local_sq,
                spot_mask_clean=spot_clean,
                local_mask_sq=local_sq,
                constellation_desc=constellation_desc,
                delaunay_desc=delaunay_desc,
            )

    return SpotArtifactsBundle(
        body_masks_clean=body_masks_clean,
        body_local_masks_square=body_local_masks_square,
        spot_masks_clean=masks_clean,
        local_masks_square=local_masks_square,
        constellation_desc=np.stack(constellation_desc_list, axis=0).astype(np.float32),
        delaunay_desc=np.stack(delaunay_desc_list, axis=0).astype(np.float32),
    )


def resolve_local_mask_artifacts(
    artifacts: SpotArtifactsBundle,
    *,
    mask_mode: str,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    mode = str(mask_mode).strip().lower()
    if mode == "body":
        return artifacts.body_masks_clean, artifacts.body_local_masks_square
    if mode == "spot":
        return artifacts.spot_masks_clean, artifacts.local_masks_square
    raise ValueError(f"Unsupported salamander local mask mode: {mask_mode!r}")


def cosine_similarity_matrix_from_vectors(
    vectors: np.ndarray,
    *,
    pairs: list[tuple[int, int]] | None = None,
) -> np.ndarray:
    """Cosine matrix with optional pair restriction (`NaN` outside scored pairs)."""
    if vectors.ndim != 2:
        raise ValueError(f"Expected 2D descriptor matrix, got shape={vectors.shape}")
    n = int(vectors.shape[0])
    z = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)
    if pairs is None:
        mat = (z @ z.T).astype(np.float32)
        np.fill_diagonal(mat, 0.0)
        return mat

    mat = np.full((n, n), np.nan, dtype=np.float32)
    np.fill_diagonal(mat, 0.0)
    for i, j in pairs:
        ii = int(i)
        jj = int(j)
        if ii == jj:
            continue
        if ii < 0 or jj < 0 or ii >= n or jj >= n:
            continue
        score = float(np.dot(z[ii], z[jj]))
        mat[ii, jj] = score
        mat[jj, ii] = score
    return mat


__all__ = [
    "SpotArtifactsBundle",
    "build_or_load_spot_artifacts",
    "cosine_similarity_matrix_from_vectors",
    "resolve_local_mask_artifacts",
]
