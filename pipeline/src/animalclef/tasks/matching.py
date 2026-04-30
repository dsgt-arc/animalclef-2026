"""Local matching — LightGlue branches, Kornia SIFT, LocalFeatureStore.

Stage 3 of the DAG. Runs keypoint detection + matching on every candidate
pair from retrieval and summarises the result into numeric columns the
pair model can consume.

::

    TopKRetrieval ──► tt_idx/tt_sim, tg_idx/tg_sim
                                 │
                                 ▼
                      RunLocalMatching
                                 │
             LocalFeatureStore (image cache)
                                 │
           ┌───────────┬─────────┼──────────┬───────────┐
           ▼           ▼         ▼          ▼           ▼
     lg_superpoint  lg_sift  lg_aliked  lg_disk     k_sift
     (LightGlue branches; each produces n_matches,  (Kornia SIFT +
      inlier count, score bins _s08, etc.)           mutual-NN count)
           │           │         │          │           │
           └───────────┴────┬────┴──────────┴───────────┘
                            ▼
                 {species}/matching/pairs.parquet
                 columns: i, j, collection ∈ {tt, tg}, sim_global,
                          rank_ij, mutual_topk, common_nbrs,
                          orient_same, orient_missing, lg_*_*, k_*_*

Which branches are active is controlled by
``species_config.yaml:active_local_branches``.

Adding a branch
---------------
1. New ``<Name>Branch`` class following ``OfficialLightGlueBranch``:
   ``summarize_pair(img_a, img_b) -> Dict[str, float]``.
2. Register in ``LocalFeatureStore`` initialisation.
3. Add the branch name to ``active_local_branches`` in the YAML.
4. Ensure the new columns are numeric (picked up automatically by
   ``calibration.get_feature_cols``).

Canonical-UV image source
-------------------------
When a species configures the ``fauna_canonical_uv`` preprocessing op, the
``path_map`` handed to ``LocalFeatureStore`` is built from the manifest's
``canonical_uv_path`` column instead of ``processed_path``. All active local
branches (``lg_superpoint``, ``lg_sift``, ``lg_aliked``, ``lg_disk``, …)
operate on the canonical UV PNG transparently — no branch-level changes.

Global feature extraction stays on the natural image (``processed_path``):
retrieval / shortlisting must see the actual lynx, not the UV chart.

CPU safety
----------
``kornia`` and ``lightglue`` are only imported inside class ``__init__``
bodies — they're optional ``gpu`` extras and importing them at module top
would break CPU-only installs.
"""

from __future__ import annotations

import json
import os
from collections import OrderedDict
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image, UnidentifiedImageError

from ..data import get_species_meta, load_dataset
from .preprocessing import PreprocessSplitImages, get_preprocess_steps
from ..timing import timed_event
from .base import BaseTask, atomic_write_path
from .retrieval import (
    TopKRetrieval,
    build_neighbor_sets,
    directed_pairs,
    unique_sym_pairs,
)


# Defaults used if callers don't pass explicit cache caps.
DEFAULT_IMAGE_CACHE_SIZE = 2048
DEFAULT_FEATURE_CACHE_SIZE = 8192


def filter_topk_by_validity(
    knn_idx: np.ndarray,
    knn_sim: np.ndarray,
    valid: "frozenset[int]",
    k: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-row, drop entries whose index is not in ``valid``; take first ``k``.

    Used in canonical-UV mode to backfill: if the top-K nearest neighbours
    of a test image happen to have failed UV, valid lower-ranked candidates
    fill their slots instead of silently shrinking the pair list.

    Rows with fewer than ``k`` valid entries are right-padded with a
    sentinel value of ``-1`` (and ``0.0`` similarity). Downstream
    ``unique_sym_pairs`` / ``directed_pairs`` keep ``i == j`` filters that
    naturally drop these rows; we additionally filter pairs with negative
    indices afterwards in ``RunLocalMatching.run``.
    """
    n_rows, _ = knn_idx.shape
    out_idx = np.full((n_rows, k), -1, dtype=knn_idx.dtype)
    out_sim = np.zeros((n_rows, k), dtype=knn_sim.dtype)
    for i in range(n_rows):
        kept = 0
        for col in range(knn_idx.shape[1]):
            if kept >= k:
                break
            j = int(knn_idx[i, col])
            if j in valid:
                out_idx[i, kept] = knn_idx[i, col]
                out_sim[i, kept] = knn_sim[i, col]
                kept += 1
    return out_idx, out_sim


def canonical_synthetic_path(rel_path: str, view_key: str) -> str:
    return f"{rel_path}::canonical_view={view_key}"


def _parse_canonical_uv_paths(value: Any) -> Dict[str, str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return {}
    if isinstance(value, dict):
        return {str(k): str(v) for k, v in value.items() if v}
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return {}
        try:
            raw = json.loads(value)
        except json.JSONDecodeError:
            return {}
        if isinstance(raw, dict):
            return {str(k): str(v) for k, v in raw.items() if v}
    return {}


def build_canonical_view_path_map_from_manifest(
    manifest_df: pd.DataFrame,
    out: Optional[Dict[str, Dict[str, str]]] = None,
    synthetic_out: Optional[Dict[str, str]] = None,
) -> Dict[str, Dict[str, str]]:
    """Build ``rel_path → {view_key: synthetic_rel_path}`` for canonical views.

    ``synthetic_out`` receives the synthetic path to absolute-PNG mapping used
    by ``LocalFeatureStore``. If a manifest predates multi-view support, fall
    back to ``canonical_uv_path`` as a single ``default`` view.
    """
    out = {} if out is None else out
    synthetic_out = {} if synthetic_out is None else synthetic_out
    if "canonical_uv_path" not in manifest_df.columns:
        raise RuntimeError(
            "fauna_canonical_uv configured but manifest is missing the "
            "canonical_uv_path column. Re-run preprocessing."
        )
    cu = manifest_df.dropna(subset=["canonical_uv_path"])
    if "canonical_uv_failed" in cu.columns:
        cu = cu[~cu["canonical_uv_failed"].astype(bool)]
    for row in cu.itertuples(index=False):
        rel = str(row.path)
        view_abs = {}
        if "canonical_uv_paths" in cu.columns:
            view_abs = _parse_canonical_uv_paths(row.canonical_uv_paths)
        if not view_abs:
            view_abs = {"default": str(row.canonical_uv_path)}
        view_rel: Dict[str, str] = {}
        for view_key, abs_path in view_abs.items():
            synth = canonical_synthetic_path(rel, view_key)
            synthetic_out[synth] = abs_path
            view_rel[view_key] = synth
        out[rel] = view_rel
    return out


def build_path_map_from_manifest(
    manifest_df: pd.DataFrame,
    use_canonical_uv: bool,
    out: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Project a preprocessing manifest into a ``rel_path → abs_path`` map.

    When ``use_canonical_uv`` is True, the map points at the per-image
    canonical UV PNG. Rows with a null ``canonical_uv_path`` or
    ``canonical_uv_failed=True`` are deliberately omitted — callers are
    expected to filter pairs touching unmapped images upstream.

    When False, the map is the existing ``processed_path`` projection
    (DRCT-upscaled or raw, depending on chain steps).
    """
    out = {} if out is None else out
    if use_canonical_uv:
        if "canonical_uv_path" not in manifest_df.columns:
            raise RuntimeError(
                "fauna_canonical_uv configured but manifest is missing the "
                "canonical_uv_path column. Re-run preprocessing."
            )
        cu = manifest_df.dropna(subset=["canonical_uv_path"])
        if "canonical_uv_failed" in cu.columns:
            cu = cu[~cu["canonical_uv_failed"].astype(bool)]
        out.update(
            dict(
                zip(
                    cu["path"].astype(str),
                    cu["canonical_uv_path"].astype(str),
                    strict=True,
                )
            )
        )
    else:
        out.update(
            dict(
                zip(
                    manifest_df["path"].astype(str),
                    manifest_df["processed_path"].astype(str),
                    strict=True,
                )
            )
        )
    return out


LIGHTGLUE_MATCHER_CONF = dict(
    n_layers=7,
    filter_threshold=0.10,
    depth_confidence=0.90,
    width_confidence=-1,
    flash=True,
    mp=True,
)


def pil_to_tensor_rgb(img):
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def load_rgb_tensor(
    path: str,
    max_side: Optional[int] = None,
    strict: bool = False,
):
    """Decode an image to a CHW float tensor.

    With ``strict=False`` (default), decode failures are logged and a blank
    tensor is returned — matches legacy behaviour for raw image branches
    where a single bad file shouldn't fail the whole run. With
    ``strict=True``, decode failures re-raise. Strict mode is required in
    canonical-UV mode: a missing or corrupt UV PNG silently becoming a
    blank would otherwise pair against a real partner UV and produce junk
    LightGlue scores.
    """
    try:
        with Image.open(path) as img_in:
            img = img_in.convert("RGB")
    except (OSError, ValueError, UnidentifiedImageError) as exc:
        if strict:
            raise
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


def to_device_dict(d: Dict[str, Any], device) -> Dict[str, Any]:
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


def maybe_pin_memory_dict(d: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for k, v in d.items():
        if torch.is_tensor(v):
            try:
                out[k] = v.pin_memory()
            except RuntimeError:
                out[k] = v
        else:
            out[k] = v
    return out


def make_empty_local_feats(image) -> Dict[str, Any]:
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

    def extract(self, image) -> Dict[str, Any]:
        with torch.inference_mode():
            try:
                feats = self.extractor.extract(
                    image.to(self.device, non_blocking=True), resize=None
                )
                feats = detach_cpu_dict(feats)
                if self.device.type == "cuda":
                    feats = maybe_pin_memory_dict(feats)
                feats["hw"] = tuple(image.shape[-2:])
                return feats
            except (ValueError, RuntimeError, IndexError, TypeError):
                return make_empty_local_feats(image)

    def match_summary(
        self, feats0: Dict[str, Any], feats1: Dict[str, Any], prefix: str
    ) -> Dict[str, float]:
        def _zero() -> Dict[str, float]:
            return {
                f"{prefix}_n": 0,
                f"{prefix}_ratio": 0.0,
                f"{prefix}_mean": 0.0,
                f"{prefix}_sum": 0.0,
                f"{prefix}_s05": 0,
                f"{prefix}_s08": 0,
            }

        with torch.inference_mode():
            f0 = squeeze_batch_dict(feats0)
            f1 = squeeze_batch_dict(feats1)

            nk0 = int(f0["keypoints"].shape[-2]) if "keypoints" in f0 else 0
            nk1 = int(f1["keypoints"].shape[-2]) if "keypoints" in f1 else 0
            if nk0 == 0 or nk1 == 0:
                return _zero()

            try:
                out = self.matcher(
                    {
                        "image0": to_device_dict(feats0, self.device),
                        "image1": to_device_dict(feats1, self.device),
                    }
                )
                out = squeeze_batch_dict(detach_cpu_dict(out))
            except (IndexError, RuntimeError, ValueError):
                return _zero()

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
                    return torch.as_tensor(x, dtype=torch.float32).reshape(-1)
                return torch.as_tensor(x, dtype=torch.float32).reshape(-1)

            matches = _to_match_tensor(out.get("matches", None))
            scores = _to_score_tensor(
                out.get("scores", out.get("matching_scores", None)),
                n_matches=matches.shape[0],
            )

            nm = int(matches.shape[0])
            if scores.numel() != nm:
                scores = (
                    scores[:nm]
                    if scores.numel() > nm
                    else torch.ones((nm,), dtype=torch.float32)
                )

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

    def extract(self, image) -> Dict[str, Any]:
        import kornia as K

        with torch.inference_mode():
            x = image.unsqueeze(0).to(self.device, non_blocking=True)
            gray = K.color.rgb_to_grayscale(x)
            lafs, resp, desc = self.extractor(gray)
            feats = {
                "lafs": lafs.detach().cpu(),
                "responses": resp.detach().cpu(),
                "descriptors": desc.detach().cpu(),
                "hw": tuple(gray.shape[-2:]),
            }
            if self.device.type == "cuda":
                feats = maybe_pin_memory_dict(feats)
            return feats

    def match_summary(
        self, feats0: Dict[str, Any], feats1: Dict[str, Any], prefix: str, mode: str
    ) -> Dict[str, float]:
        import kornia.feature as KF

        with torch.inference_mode():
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
                dists, idxs = KF.match_fginn(
                    desc0, desc1, lafs0, lafs1, th=0.95, spatial_th=10.0
                )
            else:
                raise ValueError(mode)

            d = (
                dists.view(-1).detach().cpu().numpy()
                if len(dists)
                else np.array([], dtype=np.float32)
            )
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
    """Per-path image + feature cache across all active local-match branches.

    The image and feature caches are bounded LRUs — on a large test set the
    unbounded dict previously grew until the process OOM'd. Size limits can
    be tuned per-task via ``image_cache_size`` / ``feature_cache_size``.
    """

    def __init__(
        self,
        root_dir: str,
        max_side: int,
        max_kp: int,
        active_branches: Iterable[str],
        device,
        image_cache_size: int = DEFAULT_IMAGE_CACHE_SIZE,
        feature_cache_size: int = DEFAULT_FEATURE_CACHE_SIZE,
        path_map: Optional[Dict[str, str]] = None,
        require_path_map: bool = False,
    ):
        self.root_dir = root_dir
        self.max_side = max_side
        self.device = device
        self.active_branches = tuple(active_branches)
        self.image_cache_size = int(image_cache_size)
        self.feature_cache_size = int(feature_cache_size)
        self.image_cache: "OrderedDict[str, Any]" = OrderedDict()
        self.feature_cache: "OrderedDict[Tuple[str, str], Dict[str, Any]]" = (
            OrderedDict()
        )
        self.path_map = dict(path_map or {})
        # When True, _resolve_path raises on missing keys instead of falling
        # back to ``root_dir/rel_path``. Used in canonical-UV mode so a
        # failed UV image cannot silently match against the raw camera-trap
        # frame of its partner.
        self.require_path_map = bool(require_path_map)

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

    def _resolve_path(self, rel_path: str) -> str:
        mapped = self.path_map.get(rel_path)
        # Use ``is not None`` rather than truthiness so a manually-edited
        # manifest with empty-string paths fails loudly in strict mode
        # rather than being treated as missing.
        if mapped is not None and mapped != "":
            return mapped
        if self.require_path_map:
            # Strict mode (canonical UV): a missing entry means this image
            # had no usable canonical UV. Falling back to ``root_dir`` here
            # would silently match a raw camera-trap image against a
            # canonical UV PNG of its partner — every score would be junk.
            raise KeyError(
                f"LocalFeatureStore: rel_path {rel_path!r} not present in "
                f"path_map and require_path_map=True. The caller must "
                f"filter pairs touching unmapped images upstream."
            )
        return (
            rel_path
            if os.path.isabs(rel_path)
            else os.path.join(self.root_dir, rel_path)
        )

    def get_image(self, rel_path: str):
        if rel_path in self.image_cache:
            self.image_cache.move_to_end(rel_path)
            return self.image_cache[rel_path]
        abs_path = self._resolve_path(rel_path)
        # In strict mode (canonical UV) a corrupt / missing UV PNG must not
        # silently become a blank tensor — re-raise so the failure is loud.
        image = load_rgb_tensor(
            abs_path, max_side=self.max_side, strict=self.require_path_map
        )
        self.image_cache[rel_path] = image
        if self.image_cache_size > 0:
            while len(self.image_cache) > self.image_cache_size:
                self.image_cache.popitem(last=False)
        return image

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
        if key in self.feature_cache:
            self.feature_cache.move_to_end(key)
            return self.feature_cache[key]
        feats = self._extract(rel_path, branch)
        self.feature_cache[key] = feats
        if self.feature_cache_size > 0:
            while len(self.feature_cache) > self.feature_cache_size:
                self.feature_cache.popitem(last=False)
        return feats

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
                out.update(
                    self.k_sift.match_summary(
                        f0s, f1s, prefix="k_sift_adalam", mode="adalam"
                    )
                )
            if "k_sift_fginn" in self.active_branches:
                out.update(
                    self.k_sift.match_summary(
                        f0s, f1s, prefix="k_sift_fginn", mode="fginn"
                    )
                )
        return out


def _foreground_hist_similarity(
    img0: torch.Tensor,
    img1: torch.Tensor,
    bg_gray: float = 0.15,
    bins: int = 16,
) -> float:
    """Cheap canonical-view selector: grayscale histogram over non-bg pixels."""
    gray0 = img0.mean(dim=0).reshape(-1)
    gray1 = img1.mean(dim=0).reshape(-1)
    mask0 = (gray0 - bg_gray).abs() > 0.03
    mask1 = (gray1 - bg_gray).abs() > 0.03
    if int(mask0.sum()) == 0 or int(mask1.sum()) == 0:
        return float("-inf")
    h0 = torch.histc(gray0[mask0].float(), bins=bins, min=0.0, max=1.0)
    h1 = torch.histc(gray1[mask1].float(), bins=bins, min=0.0, max=1.0)
    h0 = h0 / h0.sum().clamp(min=1e-8)
    h1 = h1 / h1.sum().clamp(min=1e-8)
    return float(torch.minimum(h0, h1).sum().item())


class CanonicalViewSelectingStore:
    """Select one cheap best canonical view per pair, then run normal matching.

    Preprocessing may render multiple canonical surfel views. Running every
    LightGlue branch on every view is too expensive, so this wrapper chooses a
    same-view pair using a foreground histogram and delegates exactly one pair
    to the underlying ``LocalFeatureStore``.
    """

    def __init__(
        self,
        base_store: LocalFeatureStore,
        view_path_map: Dict[str, Dict[str, str]],
        policy: str = "best_histogram",
    ):
        self.base_store = base_store
        self.view_path_map = view_path_map
        self.policy = str(policy or "best_histogram")
        self._choice_cache: Dict[Tuple[str, str], str] = {}

    def _choose_view(self, path0: str, path1: str) -> str:
        key = (path0, path1) if path0 <= path1 else (path1, path0)
        if key in self._choice_cache:
            return self._choice_cache[key]
        views0 = self.view_path_map.get(path0, {})
        views1 = self.view_path_map.get(path1, {})
        common = sorted(set(views0).intersection(views1))
        if not common:
            raise KeyError(f"No common canonical views for {path0!r}, {path1!r}")
        if self.policy in {"first", "default"} or len(common) == 1:
            best = common[0]
        else:
            best = common[0]
            best_score = float("-inf")
            for view in common:
                img0 = self.base_store.get_image(views0[view])
                img1 = self.base_store.get_image(views1[view])
                score = _foreground_hist_similarity(img0, img1)
                if score > best_score:
                    best_score = score
                    best = view
        self._choice_cache[key] = best
        return best

    def summarize_pair(self, path0: str, path1: str) -> Dict[str, float]:
        view = self._choose_view(path0, path1)
        return self.base_store.summarize_pair(
            self.view_path_map[path0][view],
            self.view_path_map[path1][view],
        )


class RunLocalMatching(BaseTask):
    """Run local matching for the shortlist of retrieval candidates.

    Writes ``matching/local_scores.parquet`` with a ``collection`` column
    distinguishing test-test (``tt``) vs test-train (``tg``) pairs.
    """

    resources = {"gpu": 1}

    def _cfg(self) -> Dict[str, Any]:
        cfg = self.species_cfg()
        cfg.setdefault("model_type", "miewid")
        cfg.setdefault("retrieval_k_test", 40)
        cfg.setdefault("retrieval_k_train", 30 if self.has_train else 0)
        cfg.setdefault("pair_k_test", cfg["retrieval_k_test"])
        cfg.setdefault("pair_k_train", cfg["retrieval_k_train"])
        cfg.setdefault("local_max_side", 512)
        cfg.setdefault("local_max_kp", 2048)
        cfg.setdefault(
            "active_local_branches",
            ["lg_superpoint", "lg_sift", "lg_aliked", "lg_disk"],
        )
        cfg.setdefault("image_cache_size", DEFAULT_IMAGE_CACHE_SIZE)
        cfg.setdefault("feature_cache_size", DEFAULT_FEATURE_CACHE_SIZE)
        return cfg

    def _preprocess_tasks(self) -> Dict[str, PreprocessSplitImages]:
        cfg = self.species_cfg()
        if not get_preprocess_steps(cfg):
            return {}
        reqs = {
            "preprocess_test": PreprocessSplitImages(
                species=self.species,
                data_root=self.data_root,
                artifact_root=self.artifact_root,
                config_path=self.config_path,
                limit=self.limit,
                split="test",
            )
        }
        if self.has_train:
            reqs["preprocess_train"] = PreprocessSplitImages(
                species=self.species,
                data_root=self.data_root,
                artifact_root=self.artifact_root,
                config_path=self.config_path,
                limit=self.limit,
                split="train",
            )
        return reqs

    def requires(self):
        cfg = self._cfg()
        retrieval = TopKRetrieval(
            species=self.species,
            data_root=self.data_root,
            artifact_root=self.artifact_root,
            config_path=self.config_path,
            limit=self.limit,
            backbone=str(cfg["model_type"]),
            retrieval_k_test=int(cfg["retrieval_k_test"]),
            retrieval_k_train=int(cfg["retrieval_k_train"]) if self.has_train else 0,
        )
        preprocess = self._preprocess_tasks()
        if not preprocess:
            return retrieval
        return {"retrieval": retrieval, **preprocess}

    def output(self):
        return self.output_path("matching", "local_scores.parquet")

    def run(self):
        from .calibration import build_pair_df

        cfg = self._cfg()

        reqs = self.requires()
        retrieval_task = reqs["retrieval"] if isinstance(reqs, dict) else reqs
        knn = np.load(retrieval_task.output().path)
        tt_idx = knn["tt_idx"]
        tt_sim = knn["tt_sim"]
        has_tg = "tg_idx" in knn.files
        tg_idx = knn["tg_idx"] if has_tg else None
        tg_sim = knn["tg_sim"] if has_tg else None

        dataset = load_dataset(str(self.data_root))
        meta = dataset.metadata
        sp_test = get_species_meta(
            meta, str(self.species), "test", limit=int(self.limit)
        )
        sp_train = (
            get_species_meta(meta, str(self.species), "train", limit=int(self.limit))
            if self.has_train
            else pd.DataFrame()
        )

        from .preprocessing import has_canonical_uv_step

        use_canonical_uv = has_canonical_uv_step(self.species_cfg())
        path_map: Dict[str, str] = {}
        view_path_map: Dict[str, Dict[str, str]] = {}

        if isinstance(reqs, dict):
            if "preprocess_test" in reqs:
                manifest = pd.read_parquet(reqs["preprocess_test"].output().path)
                if use_canonical_uv:
                    build_canonical_view_path_map_from_manifest(
                        manifest,
                        out=view_path_map,
                        synthetic_out=path_map,
                    )
                    build_path_map_from_manifest(manifest, True, out=path_map)
                else:
                    build_path_map_from_manifest(manifest, False, out=path_map)
            if "preprocess_train" in reqs:
                manifest = pd.read_parquet(reqs["preprocess_train"].output().path)
                if use_canonical_uv:
                    build_canonical_view_path_map_from_manifest(
                        manifest,
                        out=view_path_map,
                        synthetic_out=path_map,
                    )
                    build_path_map_from_manifest(manifest, True, out=path_map)
                else:
                    build_path_map_from_manifest(manifest, False, out=path_map)

        # In canonical-UV mode, drop any candidate pair where either image
        # has no usable canonical UV. We must do this BEFORE handing pairs
        # to LocalFeatureStore — its strict resolver will raise otherwise,
        # and silently falling back to raw images would poison every score.
        if use_canonical_uv:
            test_paths = sp_test["path"].astype(str).tolist()
            train_paths = sp_train["path"].astype(str).tolist() if len(sp_train) else []
            valid_test_idx = frozenset(
                i for i, p in enumerate(test_paths) if p in view_path_map
            )
            valid_train_idx = frozenset(
                i for i, p in enumerate(train_paths) if p in view_path_map
            )
            n_test_dropped = len(test_paths) - len(valid_test_idx)
            n_train_dropped = len(train_paths) - len(valid_train_idx)
            if n_test_dropped or n_train_dropped:
                print(
                    f"[matching] canonical UV: dropping {n_test_dropped}/"
                    f"{len(test_paths)} test and {n_train_dropped}/"
                    f"{len(train_paths)} train images with missing UV"
                )
        else:
            valid_test_idx = None
            valid_train_idx = None

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        store = LocalFeatureStore(
            root_dir=str(self.data_root),
            max_side=int(cfg["local_max_side"]),
            max_kp=int(cfg["local_max_kp"]),
            active_branches=tuple(cfg["active_local_branches"]),
            device=device,
            image_cache_size=int(cfg["image_cache_size"]),
            feature_cache_size=int(cfg["feature_cache_size"]),
            path_map=path_map,
            require_path_map=use_canonical_uv,
        )
        if use_canonical_uv:
            store = CanonicalViewSelectingStore(
                store,
                view_path_map,
                policy=str(cfg.get("canonical_match_view_policy", "best_histogram")),
            )

        # test-test pairs
        pair_k_test = (
            min(int(cfg["pair_k_test"]), tt_idx.shape[1]) if tt_idx.ndim == 2 else 0
        )
        if pair_k_test > 0 and valid_test_idx is not None:
            # E: backfill — drop unmapped neighbours per row, then take
            # first pair_k_test valid candidates. Without this, a test
            # image whose top neighbours have failed UV gets fewer pairs
            # than configured.
            tt_idx_f, tt_sim_f = filter_topk_by_validity(
                tt_idx, tt_sim, valid_test_idx, pair_k_test
            )
            tt_pairs = unique_sym_pairs(tt_idx_f, tt_sim_f)
            # filter_topk_by_validity drops invalid *neighbours* per row,
            # but unique_sym_pairs iterates every row including invalid
            # ones — so we still need an endpoint check on i. Drop sentinel
            # padding (-1) and any pair where either endpoint is unmapped.
            tt_pairs = [
                p for p in tt_pairs if p[0] in valid_test_idx and p[1] in valid_test_idx
            ]
        elif pair_k_test > 0:
            tt_pairs = unique_sym_pairs(
                tt_idx[:, :pair_k_test], tt_sim[:, :pair_k_test]
            )
        else:
            tt_pairs = []
        tt_nbrs = build_neighbor_sets(tt_idx) if pair_k_test > 0 else None
        if valid_test_idx is not None and tt_nbrs is not None:
            # A: intersect neighbour sets with the validity mask so
            # common_nbrs / mutual_topk features for surviving valid-valid
            # pairs aren't inflated by phantom neighbours.
            tt_nbrs = [s & valid_test_idx for s in tt_nbrs]
        with timed_event(
            "local_matching_tt",
            species=str(self.species),
            n_pairs=int(len(tt_pairs)),
            active_branches=",".join(map(str, cfg["active_local_branches"])),
        ):
            pair_tt = build_pair_df(
                left_meta=sp_test,
                right_meta=sp_test,
                pairs=tt_pairs,
                local_store=store,
                neighbor_sets=tt_nbrs,
                symmetric=True,
                with_label=False,
            )
        pair_tt["collection"] = "tt"

        # test-train pairs
        if has_tg and len(sp_train) and int(cfg["pair_k_train"]) > 0 and tg_idx.size:
            pair_k_train = min(int(cfg["pair_k_train"]), tg_idx.shape[1])
            if valid_test_idx is not None and valid_train_idx is not None:
                # E: backfill — keep top-K valid train neighbours per test
                # image. directed_pairs iterates every test row regardless,
                # so we additionally drop pairs whose test endpoint is
                # invalid plus sentinel-padded train slots.
                tg_idx_f, tg_sim_f = filter_topk_by_validity(
                    tg_idx, tg_sim, valid_train_idx, pair_k_train
                )
                tg_pairs = directed_pairs(tg_idx_f, tg_sim_f)
                tg_pairs = [
                    p
                    for p in tg_pairs
                    if p[0] in valid_test_idx and p[1] in valid_train_idx
                ]
            else:
                tg_pairs = directed_pairs(
                    tg_idx[:, :pair_k_train], tg_sim[:, :pair_k_train]
                )
            with timed_event(
                "local_matching_tg",
                species=str(self.species),
                n_pairs=int(len(tg_pairs)),
                active_branches=",".join(map(str, cfg["active_local_branches"])),
            ):
                pair_tg = build_pair_df(
                    left_meta=sp_test,
                    right_meta=sp_train,
                    pairs=tg_pairs,
                    local_store=store,
                    neighbor_sets=None,
                    symmetric=False,
                    with_label=False,
                )
            pair_tg["collection"] = "tg"
        else:
            pair_tg = pd.DataFrame()

        combined = pd.concat([pair_tt, pair_tg], ignore_index=True)

        with atomic_write_path(self.output().path) as tmp_path:
            combined.to_parquet(tmp_path, index=False)
