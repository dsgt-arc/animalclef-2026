#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
import types
from typing import Any

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TVF
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
EXPERIMENT_TRACK_DIR = SCRIPT_DIR.parents[1]
REPO_ROOT = SCRIPT_DIR.parents[3]
SRC_DIR = REPO_ROOT / "src"
for candidate in (EXPERIMENT_TRACK_DIR, REPO_ROOT, SRC_DIR):
    candidate_text = str(candidate)
    if candidate_text not in sys.path:
        sys.path.insert(0, candidate_text)

from _shortlist_audit_utils import (  # noqa: E402
    DEFAULT_B_VALUES,
    build_true_pair_array,
    evaluate_knn_variant,
    fmt_metric,
    metrics_at_b,
    normalize_b_values,
    pair_keys,
    select_eval_frame,
    true_pair_subset_frame,
    write_json,
)
from preprocessed_cache_utils import (  # noqa: E402
    cache_is_ready,
    load_preprocessed_cache_manifest,
    load_preprocessed_cache_summary,
)
from animalclef_pipeline.config import PipelineConfig, _update_dataclass, load_config  # noqa: E402
from animalclef_pipeline.data import list_dataset_bundles, load_competition_metadata  # noqa: E402
from animalclef_pipeline.logging import log as _log  # noqa: E402
from animalclef_pipeline.runtime_status import ExperimentStatusWriter  # noqa: E402
from animalclef_pipeline.shortlist.knn import build_knn_from_similarity  # noqa: E402
from animalclef_pipeline.utils import set_seed  # noqa: E402


@dataclass
class AuditSettings:
    protocol: str = "full_labeled_train"
    b_values: list[int] = field(default_factory=lambda: [300])
    compare_b: int = 300
    rrf_k: int = 60
    limit_items: int | None = None
    save_score_matrices: bool = False
    matcher_uses_global_tta: bool = False


@dataclass
class MatcherSettings:
    name: str = "none"
    combine_mode: str = "none"
    repo_dir: str | None = None
    weights_path: str | None = None
    ckpt_path: str | None = None
    main_cfg_path: str | None = None
    data_cfg_path: str | None = None
    device: str = "cuda"
    pair_block_size: int = 256
    pair_batch_size: int = 16
    num_workers: int = 0
    image_long_edge: int = 1024
    square_pad: bool = True
    score_mode: str = "match_ratio"


@dataclass
class MambaGlueSettings:
    feature_backend: str = "superpoint"
    max_keypoints: int = 2048
    init_threshold: float = 0.1


@dataclass
class JamMaSettings:
    grayscale: bool = True
    config_merge_mode: str = "main_only"
    coarse_threshold: float | None = None


@dataclass
class ExtraSettings:
    audit: AuditSettings = field(default_factory=AuditSettings)
    matcher: MatcherSettings = field(default_factory=MatcherSettings)
    mambaglue: MambaGlueSettings = field(default_factory=MambaGlueSettings)
    jamma: JamMaSettings = field(default_factory=JamMaSettings)


@dataclass
class VariantRuntime:
    variant: str
    image_prep_seconds: float = 0.0
    matcher_prepare_seconds: float = 0.0
    pair_scoring_seconds: float = 0.0
    total_seconds: float = 0.0
    num_items: int = 0
    num_pairs: int = 0
    pairs_per_second: float | None = None


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)
CONTROL_VARIANT_NAME = "global_control"
EVAL_FRAME_ARTIFACT_NAME = "audit_eval_frame.csv"


@dataclass
class DatasetContext:
    dataset_name: str
    dataset_dir: Path
    eval_df: pd.DataFrame
    split_info: dict[str, object]
    label_ids: np.ndarray
    image_ids: np.ndarray
    identities: np.ndarray
    per_query_positive_counts: np.ndarray
    true_pairs: np.ndarray
    true_pair_keys_arr: np.ndarray
    true_pair_key_set: set[int]


class PairwiseMatcherAdapter:
    def __init__(self, settings: MatcherSettings, *, device: str):
        self.settings = settings
        self.device = device

    @property
    def name(self) -> str:
        return str(self.settings.name).strip().lower()

    def compute_similarity_matrix(self, images: list[Image.Image]) -> tuple[np.ndarray, dict[str, object]]:
        raise NotImplementedError


class _InMemoryImageDataset:
    def __init__(self, images: list[Image.Image], transform: Any):
        self._images = images
        self.transform = transform
        self.col_label = "identity"
        self.load_label = True
        self.labels = np.zeros((len(images),), dtype=np.int32)
        # wildlife-tools extractors wrap outputs into a FeatureDataset and expect
        # the source dataset to expose metadata/label-column fields like ImageDataset.
        self.metadata = pd.DataFrame({self.col_label: self.labels})

    def __len__(self) -> int:
        return len(self._images)

    def __getitem__(self, idx: int):
        image = self._images[idx]
        if self.transform is not None:
            image = self.transform(image)
        return image, int(self.labels[idx])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit Salamander shortlist coverage with MambaGlue or JamMa")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument(
        "--protocol",
        type=str,
        default=None,
        choices=["full_labeled_train", "pipeline_val"],
        help="Optional override for audit.protocol.",
    )
    parser.add_argument(
        "--b-values",
        type=int,
        nargs="+",
        default=None,
        help="Optional override for audit.b_values.",
    )
    parser.add_argument(
        "--limit-items",
        type=int,
        default=None,
        help="Optional smoke-test cap on the number of evaluation images.",
    )
    parser.add_argument(
        "--preprocessed-cache-dir",
        type=str,
        default=None,
        help="Optional path to an experiment-local cache of preprocessed Salamander images.",
    )
    parser.add_argument(
        "--control-run-dir",
        type=str,
        default=None,
        help="Optional run directory that already contains the global-control shortlist artifacts.",
    )
    return parser.parse_args()


def _normalize_optional_path(value: str | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return str(Path(text).expanduser())


def _safe_variant_name(value: str) -> str:
    return str(value).strip().lower().replace(" ", "_")


def _prepend_repo_dir(path: str | None) -> None:
    norm = _normalize_optional_path(path)
    if not norm:
        return
    if norm not in sys.path:
        sys.path.insert(0, norm)


def _resolve_matcher_path(cfg_value: str | None, env_name: str) -> str | None:
    return _normalize_optional_path(cfg_value) or _normalize_optional_path(os.environ.get(env_name))


def _resolve_device(requested: str) -> str:
    want = str(requested).strip().lower()
    if want.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return requested


def _module_spec_exists(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def _load_pipeline_and_extras(path: str | Path) -> tuple[PipelineConfig, ExtraSettings]:
    cfg = load_config(path)
    extras = ExtraSettings()
    with Path(path).expanduser().open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    for key in ("audit", "matcher", "mambaglue", "jamma"):
        if key in raw:
            _update_dataclass(getattr(extras, key), raw[key] or {})
    return cfg, extras


def _to_pil_rgb(image: Any) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, torch.Tensor):
        tensor = image.detach().cpu()
        if tensor.ndim == 2:
            tensor = tensor.unsqueeze(0)
        return TVF.to_pil_image(tensor).convert("RGB")
    if isinstance(image, np.ndarray):
        arr = np.asarray(image)
        if arr.ndim == 2:
            return Image.fromarray(arr.astype(np.uint8), mode="L").convert("RGB")
        if arr.dtype.kind == "f":
            arr = np.clip(arr, 0.0, 1.0)
            arr = np.rint(arr * 255.0).astype(np.uint8)
        else:
            arr = arr.astype(np.uint8)
        return Image.fromarray(arr).convert("RGB")
    raise TypeError(f"Unsupported image type: {type(image)!r}")


def _resize_and_pad(image: Image.Image, long_edge: int, *, square_pad: bool, grayscale: bool = False) -> torch.Tensor:
    mode = "L" if grayscale else "RGB"
    img = image.convert(mode)
    width, height = img.size
    if long_edge > 0 and max(width, height) != long_edge:
        scale = float(long_edge) / float(max(width, height))
        new_w = max(1, int(round(float(width) * scale)))
        new_h = max(1, int(round(float(height) * scale)))
        img = img.resize((new_w, new_h), resample=Image.BILINEAR)
    if square_pad:
        width, height = img.size
        side = max(width, height)
        fill = 0 if grayscale else (0, 0, 0)
        canvas = Image.new(mode, (side, side), color=fill)
        canvas.paste(img, ((side - width) // 2, (side - height) // 2))
        img = canvas
    return TVF.to_tensor(img)


def _resize_and_pad_for_jamma(
    image: Image.Image,
    long_edge: int,
    *,
    square_pad: bool,
    divisor: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    img = image.convert("RGB")
    width, height = img.size
    if long_edge > 0:
        scale = float(long_edge) / float(max(width, height))
        width = max(1, int(round(float(width) * scale)))
        height = max(1, int(round(float(height) * scale)))
    if divisor > 1:
        width = max(divisor, (width // divisor) * divisor)
        height = max(divisor, (height // divisor) * divisor)
    img = img.resize((width, height), resample=Image.BICUBIC)
    arr = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
    tensor = torch.from_numpy(arr)
    tensor = (tensor - IMAGENET_MEAN) / IMAGENET_STD
    if not square_pad:
        mask = torch.ones((height, width), dtype=torch.bool)
        return tensor.unsqueeze(0), mask
    side = max(width, height)
    padded = torch.zeros((3, side, side), dtype=torch.float32)
    padded[:, :height, :width] = tensor
    mask = torch.zeros((side, side), dtype=torch.bool)
    mask[:height, :width] = True
    return padded.unsqueeze(0), mask


def _build_preprocessed_images(
    *,
    cfg: PipelineConfig,
    dataset_name: str,
    eval_df: pd.DataFrame,
    root: str,
    limit_items: int | None,
    use_global_tta: bool,
) -> tuple[pd.DataFrame, list[Image.Image]]:
    from animalclef_pipeline.data import make_image_dataset
    from animalclef_pipeline.preprocess import (
        build_orientation_row_transform,
        build_pre_transform_for_mode,
        resolve_preprocess_mode,
    )

    mode = resolve_preprocess_mode(cfg.preprocessing, dataset_name)
    pre_transform = build_pre_transform_for_mode(
        cfg.preprocessing,
        mode,
        runtime_device=cfg.runtime.device,
        dataset_name=dataset_name,
    )
    row_transform = build_orientation_row_transform(cfg.preprocessing, dataset_name, apply_to="global")
    dataset = make_image_dataset(
        eval_df,
        root=root,
        transform=pre_transform,
        load_label=True,
        row_transform=row_transform,
    )
    max_items = len(dataset) if limit_items is None else min(len(dataset), int(limit_items))
    if max_items != len(dataset):
        eval_df = eval_df.iloc[:max_items].copy()
    images: list[Image.Image] = []
    for idx in range(max_items):
        image, _ = dataset[idx]
        item = _to_pil_rgb(image)
        if use_global_tta and bool(cfg.global_model.tta_vflip):
            item = item.transpose(Image.FLIP_TOP_BOTTOM)
        images.append(item)
    return eval_df, images


def _load_cached_images(cache_df: pd.DataFrame, *, use_global_tta: bool) -> list[Image.Image]:
    images: list[Image.Image] = []
    for _, row in cache_df.iterrows():
        image = Image.open(Path(str(row["path"])).expanduser()).convert("RGB")
        if use_global_tta:
            image = image.transpose(Image.FLIP_TOP_BOTTOM)
        images.append(image)
    return images


def _write_eval_frame_artifact(dataset_dir: Path, eval_df: pd.DataFrame) -> Path:
    path = dataset_dir / EVAL_FRAME_ARTIFACT_NAME
    eval_df.to_csv(path, index=False)
    return path


def _build_dataset_context(
    *,
    dataset_name: str,
    dataset_dir: Path,
    eval_df: pd.DataFrame,
    split_info: dict[str, object],
) -> DatasetContext:
    labels_text = eval_df["identity"].astype(str).to_numpy()
    image_ids = eval_df["image_id"].astype(str).to_numpy()
    label_ids, _ = pd.factorize(labels_text)
    label_ids = np.asarray(label_ids, dtype=np.int32)
    per_query_positive_counts = np.bincount(label_ids)[label_ids] - 1
    true_pairs = build_true_pair_array(label_ids)
    true_pair_keys_arr = pair_keys(true_pairs, n_items=len(eval_df))
    return DatasetContext(
        dataset_name=dataset_name,
        dataset_dir=dataset_dir,
        eval_df=eval_df,
        split_info=split_info,
        label_ids=label_ids,
        image_ids=image_ids,
        identities=labels_text,
        per_query_positive_counts=per_query_positive_counts,
        true_pairs=true_pairs,
        true_pair_keys_arr=true_pair_keys_arr,
        true_pair_key_set=set(int(x) for x in true_pair_keys_arr.tolist()),
    )


def _load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_control_artifacts(
    *,
    control_run_dir: Path,
    dataset_name: str,
    expected_image_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, object] | None]:
    control_dataset_dir = control_run_dir / dataset_name
    eval_frame_path = control_dataset_dir / EVAL_FRAME_ARTIFACT_NAME
    if not eval_frame_path.exists():
        raise FileNotFoundError(
            f"Control reuse requested but the eval-frame artifact is missing: {eval_frame_path}"
        )
    control_eval_df = pd.read_csv(eval_frame_path)
    control_image_ids = control_eval_df["image_id"].astype(str).to_numpy()
    if control_image_ids.shape != expected_image_ids.shape or not np.array_equal(control_image_ids, expected_image_ids):
        raise RuntimeError(
            "Control reuse requested but the image ordering does not match the current audit frame. "
            f"control_n={control_image_ids.shape[0]} current_n={expected_image_ids.shape[0]} "
            "Rebuild the control with the same protocol/cache/limit settings."
        )

    knn_indices_path = control_dataset_dir / f"{CONTROL_VARIANT_NAME}_knn_indices.npy"
    knn_scores_path = control_dataset_dir / f"{CONTROL_VARIANT_NAME}_knn_scores.npy"
    if not knn_indices_path.exists() or not knn_scores_path.exists():
        raise FileNotFoundError(
            "Control reuse requested but the expected shortlist artifacts are missing under "
            f"{control_dataset_dir}"
        )
    runtime_path = control_dataset_dir / f"{CONTROL_VARIANT_NAME}_runtime.json"
    runtime = _load_json(runtime_path) if runtime_path.exists() else None
    return np.load(knn_indices_path), np.load(knn_scores_path), runtime


def _topk_from_score_matrix(score_matrix: np.ndarray, *, k: int) -> tuple[np.ndarray, np.ndarray]:
    n_items = int(score_matrix.shape[0])
    k_eff = max(1, min(int(k), max(1, n_items - 1)))
    top_idx = np.argpartition(-score_matrix, kth=k_eff - 1, axis=1)[:, :k_eff]
    top_scores = np.take_along_axis(score_matrix, top_idx, axis=1)
    order = np.argsort(-top_scores, axis=1)
    top_idx = np.take_along_axis(top_idx, order, axis=1).astype(np.int32, copy=False)
    top_scores = np.take_along_axis(top_scores, order, axis=1).astype(np.float32, copy=False)
    return top_idx, top_scores


def _rrf_score_matrix_from_knn(knn_indices: np.ndarray, *, n_items: int, rrf_k: int) -> np.ndarray:
    score = np.zeros((n_items, n_items), dtype=np.float32)
    rows = np.arange(n_items, dtype=np.int64)
    for rank in range(int(knn_indices.shape[1])):
        nbrs = np.asarray(knn_indices[:, rank], dtype=np.int64)
        score[rows, nbrs] += np.float32(1.0 / (int(rrf_k) + rank + 1))
    np.fill_diagonal(score, -np.inf)
    return score


def _normalize_score_matrix(raw_scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(raw_scores, dtype=np.float32).copy()
    n = int(scores.shape[0])
    if scores.ndim != 2 or scores.shape[0] != scores.shape[1]:
        raise ValueError(f"Expected square score matrix, got shape={scores.shape}")
    finite = np.isfinite(scores)
    offdiag_mask = finite & ~np.eye(n, dtype=bool)
    values = scores[offdiag_mask]
    if values.size == 0:
        scores.fill(0.0)
        np.fill_diagonal(scores, 1.0)
        return scores
    min_v = float(np.min(values))
    max_v = float(np.max(values))
    if min_v >= 0.0 and max_v <= 1.0:
        norm = scores
    elif math.isclose(max_v, min_v, rel_tol=0.0, abs_tol=1e-12):
        norm = np.zeros_like(scores, dtype=np.float32)
    else:
        norm = (scores - min_v) / max(max_v - min_v, 1e-12)
    norm[~np.isfinite(norm)] = 0.0
    np.fill_diagonal(norm, 1.0)
    return np.clip(norm, 0.0, 1.0, out=norm)


def _iter_pair_blocks(n_items: int, block_size: int):
    block: list[tuple[int, int]] = []
    for i in range(max(0, n_items - 1)):
        for j in range(i + 1, n_items):
            block.append((i, j))
            if len(block) >= block_size:
                yield block
                block = []
    if block:
        yield block


def _score_from_match_statistics(*, num_matches: int, confidences: torch.Tensor | None, denom: int, mode: str) -> float:
    if mode == "matches":
        return float(num_matches)
    if denom <= 0:
        return 0.0
    if confidences is not None and confidences.numel() > 0:
        mean_conf = float(confidences.detach().float().mean().item())
        return float(num_matches) / float(denom) * mean_conf
    return float(num_matches) / float(denom)


def _first_present(mapping: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _parse_match_output(output: Any) -> tuple[int, torch.Tensor | None]:
    if isinstance(output, tuple) and output:
        return _parse_match_output(output[0])
    if isinstance(output, dict):
        if "matches0" in output:
            matches0 = output["matches0"]
            if not isinstance(matches0, torch.Tensor):
                matches0 = torch.as_tensor(matches0)
            matches0 = matches0.reshape(-1)
            valid = matches0 > -1
            confidences = output.get("matching_scores0")
            if confidences is not None:
                if not isinstance(confidences, torch.Tensor):
                    confidences = torch.as_tensor(confidences)
                confidences = confidences.reshape(-1)[valid]
            return int(valid.sum().item()), confidences
        if "matches" in output:
            matches = output["matches"]
            if not isinstance(matches, torch.Tensor):
                matches = torch.as_tensor(matches)
            n_matches = int(matches.shape[-2]) if matches.ndim >= 2 else int(matches.numel() // 2)
            confidences = _first_present(output, "matching_scores", "scores")
            if confidences is not None and not isinstance(confidences, torch.Tensor):
                confidences = torch.as_tensor(confidences)
            return n_matches, confidences
        if "mkpts0_f" in output:
            mkpts0 = output["mkpts0_f"]
            if not isinstance(mkpts0, torch.Tensor):
                mkpts0 = torch.as_tensor(mkpts0)
            confidences = _first_present(output, "mconf", "confidence")
            if confidences is not None and not isinstance(confidences, torch.Tensor):
                confidences = torch.as_tensor(confidences)
            return int(mkpts0.shape[-2] if mkpts0.ndim >= 2 else mkpts0.shape[0]), confidences
        if "scores" in output:
            scores = output["scores"]
            if not isinstance(scores, torch.Tensor):
                scores = torch.as_tensor(scores)
            return int(scores.numel()), scores.reshape(-1)
    raise RuntimeError(f"Unsupported matcher output structure: type={type(output)!r}")


def _feature_mapping(feature: Any) -> dict[str, Any]:
    if isinstance(feature, dict):
        return dict(feature)
    if hasattr(feature, "items"):
        return dict(feature.items())
    raise TypeError(f"Unsupported feature payload: {type(feature)!r}")


def _unwrap_feature_payloads(raw_features: Any) -> list[Any]:
    payload = getattr(raw_features, "features", raw_features)
    if not isinstance(payload, list):
        payload = list(payload)
    if payload and isinstance(payload[0], tuple) and len(payload[0]) == 2:
        payload = [feature for feature, _ in payload]
    return payload


def _normalize_local_feature(feature: Any, image: Image.Image) -> dict[str, torch.Tensor]:
    mapping = _feature_mapping(feature)
    keypoints = mapping.get("keypoints")
    descriptors = mapping.get("descriptors")
    if keypoints is None or descriptors is None:
        raise RuntimeError(f"Feature payload is missing keypoints/descriptors keys: {sorted(mapping)}")
    keypoints_t = torch.as_tensor(keypoints, dtype=torch.float32)
    descriptors_t = torch.as_tensor(descriptors, dtype=torch.float32)
    if descriptors_t.ndim == 3 and descriptors_t.shape[0] == 1:
        descriptors_t = descriptors_t.squeeze(0)
    if descriptors_t.ndim != 2:
        raise RuntimeError(f"Expected 2D descriptor matrix, got shape={tuple(descriptors_t.shape)}")
    if descriptors_t.shape[0] != keypoints_t.shape[0] and descriptors_t.shape[1] == keypoints_t.shape[0]:
        descriptors_t = descriptors_t.transpose(0, 1).contiguous()
    if descriptors_t.shape[0] != keypoints_t.shape[0]:
        raise RuntimeError(
            "Descriptor/keypoint count mismatch after normalization: "
            f"{tuple(descriptors_t.shape)} vs {tuple(keypoints_t.shape)}"
        )
    scores = mapping.get("keypoint_scores")
    if scores is None:
        scores = mapping.get("scores")
    if scores is None:
        scores_t = torch.ones((keypoints_t.shape[0],), dtype=torch.float32)
    else:
        scores_t = torch.as_tensor(scores, dtype=torch.float32).reshape(-1)
    image_size = torch.tensor([int(image.height), int(image.width)], dtype=torch.int32)
    return {
        "keypoints": keypoints_t,
        "descriptors": descriptors_t,
        "keypoint_scores": scores_t,
        "image_size": image_size,
    }


def _invoke_model_with_attempts(model: Any, payloads: list[dict[str, Any]]) -> Any:
    errors: list[str] = []
    callables: list[Any] = [model]
    for attr in ("match", "forward", "matcher", "model"):
        obj = getattr(model, attr, None)
        if callable(obj):
            callables.append(obj)
    for fn in callables:
        for payload in payloads:
            try:
                return fn(payload)
            except TypeError as exc:
                errors.append(f"{getattr(fn, '__name__', type(fn).__name__)}: {exc}")
    raise RuntimeError("All matcher invocation attempts failed. Errors: " + " | ".join(errors))


def _load_module_from_path(module_name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to build an import spec for module path: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _clone_cfg_node(node: Any) -> Any:
    return node.clone() if hasattr(node, "clone") else node


def _default_jamma_config_path(repo_dir: str | None, relative_path: str) -> str | None:
    if not repo_dir:
        return None
    return str((Path(repo_dir).expanduser() / relative_path).resolve())


def _ensure_jamma_lightning_shim() -> None:
    try:
        import pytorch_lightning.profiler  # noqa: F401
        import pytorch_lightning.utilities  # noqa: F401
        return
    except ModuleNotFoundError:
        pass

    from contextlib import contextmanager

    profiler_module = types.ModuleType("pytorch_lightning.profiler")

    class PassThroughProfiler:
        @contextmanager
        def profile(self, action_name: str):
            yield action_name

    class SimpleProfiler(PassThroughProfiler):
        def start(self, *args, **kwargs):
            return None

        def stop(self, *args, **kwargs):
            return None

        def summary(self, *args, **kwargs):
            return ""

    class PyTorchProfiler(SimpleProfiler):
        pass

    utilities_module = types.ModuleType("pytorch_lightning.utilities")

    def rank_zero_only(fn):
        return fn

    profiler_module.SimpleProfiler = SimpleProfiler
    profiler_module.PassThroughProfiler = PassThroughProfiler
    profiler_module.PyTorchProfiler = PyTorchProfiler
    utilities_module.rank_zero_only = rank_zero_only

    root_module = sys.modules.get("pytorch_lightning")
    if root_module is None:
        root_module = types.ModuleType("pytorch_lightning")
        sys.modules["pytorch_lightning"] = root_module
    root_module.profiler = profiler_module
    root_module.utilities = utilities_module
    sys.modules["pytorch_lightning.profiler"] = profiler_module
    sys.modules["pytorch_lightning.utilities"] = utilities_module


def _build_jamma_runtime_config(
    *,
    repo_dir: str | None,
    main_cfg_path: str | None,
    data_cfg_path: str | None,
    merge_mode: str,
    coarse_threshold: float | None,
) -> tuple[dict[str, Any], dict[str, object]]:
    _prepend_repo_dir(repo_dir)
    _ensure_jamma_lightning_shim()
    from demo.utlis import cfg as demo_cfg

    config = json.loads(json.dumps(demo_cfg))
    mode = str(merge_mode).strip().lower()
    resolved_main_cfg_path = _normalize_optional_path(main_cfg_path) or _default_jamma_config_path(
        repo_dir, "configs/jamma/outdoor/test.py"
    )
    resolved_data_cfg_path = _normalize_optional_path(data_cfg_path) or _default_jamma_config_path(
        repo_dir, "configs/data/megadepth_test_1500.py"
    )
    metadata: dict[str, object] = {
        "config_merge_mode": mode,
        "main_cfg_path": resolved_main_cfg_path,
        "data_cfg_path": resolved_data_cfg_path,
    }

    if mode not in {"", "none", "demo_only"}:
        main_cfg_node = None
        if mode in {"main_only", "main_and_data"}:
            if not resolved_main_cfg_path:
                raise RuntimeError("JamMa main config merge was requested, but no main config path was resolved.")
            main_module = _load_module_from_path(
                "ret07_jamma_main_cfg",
                Path(resolved_main_cfg_path).expanduser(),
            )
            main_cfg_node = _clone_cfg_node(getattr(main_module, "cfg"))
        if main_cfg_node is not None and hasattr(main_cfg_node, "JAMMA"):
            jamma_cfg = main_cfg_node.JAMMA
            config["coarse"]["d_model"] = int(jamma_cfg.COARSE.D_MODEL)
            config["fine"]["d_model"] = int(jamma_cfg.FINE.D_MODEL)
            config["fine"]["thr"] = float(jamma_cfg.FINE.THR)
            config["fine"]["inference"] = bool(jamma_cfg.FINE.INFERENCE)
            config["fine"]["dsmax_temperature"] = float(jamma_cfg.FINE.DSMAX_TEMPERATURE)
            config["match_coarse"]["thr"] = float(jamma_cfg.MATCH_COARSE.THR)
            config["match_coarse"]["use_sm"] = bool(jamma_cfg.MATCH_COARSE.USE_SM)
            config["match_coarse"]["border_rm"] = int(jamma_cfg.MATCH_COARSE.BORDER_RM)
            config["match_coarse"]["inference"] = bool(jamma_cfg.MATCH_COARSE.INFERENCE)
            config["match_coarse"]["dsmax_temperature"] = float(jamma_cfg.MATCH_COARSE.DSMAX_TEMPERATURE)
            config["fine_window_size"] = int(jamma_cfg.FINE_WINDOW_SIZE)
            config["resolution"] = list(jamma_cfg.RESOLUTION)

        if mode in {"data_only", "main_and_data"}:
            if not resolved_data_cfg_path:
                raise RuntimeError("JamMa data config merge was requested, but no data config path was resolved.")
            data_module = _load_module_from_path(
                "ret07_jamma_data_cfg",
                Path(resolved_data_cfg_path).expanduser(),
            )
            data_cfg_node = _clone_cfg_node(getattr(data_module, "cfg"))
            if hasattr(data_cfg_node, "DATASET"):
                metadata["data_image_long_edge"] = int(getattr(data_cfg_node.DATASET, "MGDPT_IMG_RESIZE", 0))
                metadata["data_square_pad"] = bool(getattr(data_cfg_node.DATASET, "MGDPT_IMG_PAD", True))

    if coarse_threshold is not None:
        config["match_coarse"]["thr"] = float(coarse_threshold)
    return config, metadata


class MambaGlueAdapter(PairwiseMatcherAdapter):
    def __init__(self, settings: MatcherSettings, *, device: str, variant: MambaGlueSettings):
        super().__init__(settings, device=device)
        self.variant = variant
        self.repo_dir = _resolve_matcher_path(settings.repo_dir, "MAMBAGLUE_REPO_DIR")
        self.weights_path = _resolve_matcher_path(settings.weights_path, "MAMBAGLUE_WEIGHTS_PATH")

    def _load_model(self) -> Any:
        _prepend_repo_dir(self.repo_dir)
        import_candidates = [
            ("mambaglue", "MambaGlue"),
            ("mambaglue.matcher", "MambaGlue"),
            ("mambaglue.models.mambaglue", "MambaGlue"),
        ]
        last_error: Exception | None = None
        cls = None
        for module_name, attr_name in import_candidates:
            try:
                module = importlib.import_module(module_name)
                cls = getattr(module, attr_name, None)
                if cls is not None:
                    break
            except Exception as exc:
                last_error = exc
        if cls is None:
            raise RuntimeError(
                "Unable to import a MambaGlue model class. Set matcher.repo_dir or MAMBAGLUE_REPO_DIR to a "
                "local MambaGlue checkout installed per docs/references/literature/retrieval/mambaglue.md."
            ) from last_error
        model = None
        feature_name = str(self.variant.feature_backend).strip().lower()
        feature_defaults = dict(getattr(cls, "features", {}).get(feature_name, {}))
        manual_feature_conf = {k: v for k, v in feature_defaults.items() if k != "weights"}
        if self.weights_path:
            for kwargs in (
                {"features": None, "weights": None, **manual_feature_conf},
                {"features": None, **manual_feature_conf},
                {"features": None},
            ):
                try:
                    model = cls(**kwargs)
                    break
                except TypeError:
                    continue
        else:
            for kwargs in (
                {"features": feature_name},
                {"feature_name": feature_name},
                {"feature_type": feature_name},
                {},
            ):
                try:
                    model = cls(**kwargs)
                    break
                except TypeError:
                    continue
        if model is None:
            model = cls()
        if self.weights_path:
            state = torch.load(self.weights_path, map_location="cpu")
            if isinstance(state, dict):
                for key in ("state_dict", "model", "weights"):
                    if key in state and isinstance(state[key], dict):
                        state = state[key]
                        break
            model.load_state_dict(state, strict=False)
        if hasattr(model, "to"):
            model = model.to(self.device)
        if hasattr(model, "eval"):
            model = model.eval()
        return model

    def _extract_features(self, images: list[Image.Image]) -> list[dict[str, torch.Tensor]]:
        from wildlife_tools.features import AlikedExtractor, DiskExtractor, SiftExtractor, SuperPointExtractor
        backend = str(self.variant.feature_backend).strip().lower()
        extractor_map = {
            "aliked": AlikedExtractor,
            "disk": DiskExtractor,
            "sift": SiftExtractor,
            "superpoint": SuperPointExtractor,
        }
        if backend not in extractor_map:
            raise ValueError(f"Unsupported MambaGlue feature backend: {backend!r}")
        extractor_cls = extractor_map[backend]
        extractor = extractor_cls(max_num_keypoints=int(self.variant.max_keypoints), device=self.device)
        if hasattr(extractor, "num_workers"):
            extractor.num_workers = max(0, int(self.settings.num_workers))
        transform = lambda image: _resize_and_pad(  # noqa: E731
            image,
            long_edge=int(self.settings.image_long_edge),
            square_pad=bool(self.settings.square_pad),
            grayscale=False,
        )
        dataset = _InMemoryImageDataset(images, transform=transform)
        attempts: list[tuple[str, Any]] = [("extractor(dataset)", lambda: extractor(dataset))]
        if hasattr(extractor, "extract"):
            attempts.append(("extractor.extract(dataset)", lambda: extractor.extract(dataset)))
        raw_features = None
        errors: list[str] = []
        for label, build in attempts:
            try:
                raw_features = build()
                break
            except Exception as exc:
                errors.append(f"{label}: {type(exc).__name__}: {exc}")
        if raw_features is None:
            raise RuntimeError("Failed to extract local features for MambaGlue. " + " | ".join(errors))
        raw_features = _unwrap_feature_payloads(raw_features)
        if len(raw_features) != len(images):
            raise RuntimeError(
                f"MambaGlue feature extraction returned {len(raw_features)} items for {len(images)} images."
            )
        return [_normalize_local_feature(feature, image) for feature, image in zip(raw_features, images)]

    def _score_pair(self, model: Any, feat_a: dict[str, torch.Tensor], feat_b: dict[str, torch.Tensor]) -> float:
        if feat_a["keypoints"].shape[0] < 2 or feat_b["keypoints"].shape[0] < 2:
            return 0.0
        nested_payload = {
            "image0": {
                "keypoints": feat_a["keypoints"].unsqueeze(0).to(self.device),
                "descriptors": feat_a["descriptors"].unsqueeze(0).to(self.device),
                "image_size": feat_a["image_size"].unsqueeze(0).to(self.device),
            },
            "image1": {
                "keypoints": feat_b["keypoints"].unsqueeze(0).to(self.device),
                "descriptors": feat_b["descriptors"].unsqueeze(0).to(self.device),
                "image_size": feat_b["image_size"].unsqueeze(0).to(self.device),
            },
        }
        if "keypoint_scores" in feat_a:
            nested_payload["image0"]["keypoint_scores"] = feat_a["keypoint_scores"].unsqueeze(0).to(self.device)
        if "keypoint_scores" in feat_b:
            nested_payload["image1"]["keypoint_scores"] = feat_b["keypoint_scores"].unsqueeze(0).to(self.device)
        with torch.inference_mode():
            output = model(nested_payload)
        num_matches, confidences = _parse_match_output(output)
        denom = min(int(feat_a["keypoints"].shape[0]), int(feat_b["keypoints"].shape[0]))
        return _score_from_match_statistics(
            num_matches=num_matches,
            confidences=confidences,
            denom=denom,
            mode=self.settings.score_mode,
        )

    def compute_similarity_matrix(self, images: list[Image.Image]) -> tuple[np.ndarray, dict[str, object]]:
        n_items = len(images)
        score_mat = np.full((n_items, n_items), np.nan, dtype=np.float32)
        np.fill_diagonal(score_mat, 1.0)
        t0 = time.perf_counter()
        features = self._extract_features(images)
        t_features = time.perf_counter() - t0
        t1 = time.perf_counter()
        model = self._load_model()
        t_model = time.perf_counter() - t1
        n_pairs = n_items * max(0, n_items - 1) // 2
        t2 = time.perf_counter()
        for block in _iter_pair_blocks(n_items, max(1, int(self.settings.pair_block_size))):
            for i, j in block:
                score = self._score_pair(model, features[i], features[j])
                score_mat[i, j] = score
                score_mat[j, i] = score
        scoring_seconds = time.perf_counter() - t2
        total_seconds = t_features + t_model + scoring_seconds
        pairs_per_second = float(n_pairs / scoring_seconds) if scoring_seconds > 0 else None
        return _normalize_score_matrix(score_mat), {
            "variant": "mambaglue",
            "image_prep_seconds": 0.0,
            "matcher_prepare_seconds": float(t_features + t_model),
            "pair_scoring_seconds": float(scoring_seconds),
            "total_seconds": float(total_seconds),
            "num_items": int(n_items),
            "num_pairs": int(n_pairs),
            "pairs_per_second": pairs_per_second,
            "repo_dir": self.repo_dir,
            "weights_path": self.weights_path,
            "feature_backend": self.variant.feature_backend,
            "max_keypoints": int(self.variant.max_keypoints),
        }


class JamMaAdapter(PairwiseMatcherAdapter):
    def __init__(self, settings: MatcherSettings, *, device: str, variant: JamMaSettings):
        super().__init__(settings, device=device)
        self.variant = variant
        self.repo_dir = _resolve_matcher_path(settings.repo_dir, "JAMMA_REPO_DIR")
        self.ckpt_path = _resolve_matcher_path(settings.ckpt_path, "JAMMA_CKPT_PATH")
        self.main_cfg_path = _resolve_matcher_path(settings.main_cfg_path, "JAMMA_MAIN_CFG_PATH")
        self.data_cfg_path = _resolve_matcher_path(settings.data_cfg_path, "JAMMA_DATA_CFG_PATH")

    def _load_model(self) -> Any:
        _prepend_repo_dir(self.repo_dir)
        _ensure_jamma_lightning_shim()
        try:
            from demo.utlis import JamMa as DemoJamMa
        except Exception as exc:
            raise RuntimeError(
                "Unable to import JamMa demo wrapper. Set matcher.repo_dir or JAMMA_REPO_DIR to a local JamMa "
                "checkout with its inference dependencies installed."
            ) from exc
        config, config_metadata = _build_jamma_runtime_config(
            repo_dir=self.repo_dir,
            main_cfg_path=self.main_cfg_path,
            data_cfg_path=self.data_cfg_path,
            merge_mode=self.variant.config_merge_mode,
            coarse_threshold=self.variant.coarse_threshold,
        )
        self._config_metadata = config_metadata
        pretrained = self.ckpt_path if self.ckpt_path else "official"
        model = DemoJamMa(config=config, pretrained=pretrained)
        if hasattr(model, "to"):
            model = model.to(self.device)
        if hasattr(model, "eval"):
            model = model.eval()
        return model

    def _score_pair(self, model: Any, image_a: Image.Image, image_b: Image.Image) -> float:
        tensor_a, mask_a = _resize_and_pad_for_jamma(
            image_a,
            long_edge=int(self.settings.image_long_edge),
            square_pad=bool(self.settings.square_pad),
        )
        tensor_b, mask_b = _resize_and_pad_for_jamma(
            image_b,
            long_edge=int(self.settings.image_long_edge),
            square_pad=bool(self.settings.square_pad),
        )
        payload = {
            "imagec_0": tensor_a.to(self.device),
            "imagec_1": tensor_b.to(self.device),
            "mask0": F.interpolate(mask_a[None, None].float(), scale_factor=0.125, mode="nearest")[0].bool().to(self.device),
            "mask1": F.interpolate(mask_b[None, None].float(), scale_factor=0.125, mode="nearest")[0].bool().to(self.device),
        }
        with torch.inference_mode():
            output = model(payload)
        output = payload if output is None else output
        num_matches, confidences = _parse_match_output(output)
        denom = min(int(mask_a.sum().item()), int(mask_b.sum().item()))
        return _score_from_match_statistics(
            num_matches=num_matches,
            confidences=confidences,
            denom=denom,
            mode=self.settings.score_mode,
        )

    def compute_similarity_matrix(self, images: list[Image.Image]) -> tuple[np.ndarray, dict[str, object]]:
        n_items = len(images)
        score_mat = np.full((n_items, n_items), np.nan, dtype=np.float32)
        np.fill_diagonal(score_mat, 1.0)
        t0 = time.perf_counter()
        model = self._load_model()
        prepare_seconds = time.perf_counter() - t0
        n_pairs = n_items * max(0, n_items - 1) // 2
        t1 = time.perf_counter()
        for block in _iter_pair_blocks(n_items, max(1, int(self.settings.pair_block_size))):
            for i, j in block:
                score = self._score_pair(model, images[i], images[j])
                score_mat[i, j] = score
                score_mat[j, i] = score
        scoring_seconds = time.perf_counter() - t1
        total_seconds = prepare_seconds + scoring_seconds
        pairs_per_second = float(n_pairs / scoring_seconds) if scoring_seconds > 0 else None
        return _normalize_score_matrix(score_mat), {
            "variant": "jamma",
            "image_prep_seconds": 0.0,
            "matcher_prepare_seconds": float(prepare_seconds),
            "pair_scoring_seconds": float(scoring_seconds),
            "total_seconds": float(total_seconds),
            "num_items": int(n_items),
            "num_pairs": int(n_pairs),
            "pairs_per_second": pairs_per_second,
            "repo_dir": self.repo_dir,
            "ckpt_path": self.ckpt_path,
            "main_cfg_path": self.main_cfg_path,
            "data_cfg_path": self.data_cfg_path,
            "resolved_config": getattr(self, "_config_metadata", {}),
        }


def _build_matcher_adapter(extras: ExtraSettings) -> PairwiseMatcherAdapter | None:
    name = _safe_variant_name(extras.matcher.name)
    if name in {"", "none", "off"}:
        return None
    device = _resolve_device(extras.matcher.device)
    if name == "mambaglue":
        repo_dir = _resolve_matcher_path(extras.matcher.repo_dir, "MAMBAGLUE_REPO_DIR")
        weights_path = _resolve_matcher_path(extras.matcher.weights_path, "MAMBAGLUE_WEIGHTS_PATH")
        if not repo_dir:
            raise RuntimeError(
                "MambaGlue requires matcher.repo_dir or MAMBAGLUE_REPO_DIR so the experiment can import the local checkout."
            )
        if not Path(repo_dir).is_dir():
            raise FileNotFoundError(f"MambaGlue repo checkout was not found: {repo_dir}")
        if not weights_path:
            raise RuntimeError(
                "MambaGlue requires matcher.weights_path or MAMBAGLUE_WEIGHTS_PATH. "
                "The upstream main branch still hardcodes checkpoint_best.tar when features are enabled, so this "
                "experiment always uses an explicit checkpoint path."
            )
        if not Path(weights_path).is_file():
            raise FileNotFoundError(f"MambaGlue checkpoint was not found: {weights_path}")
        _prepend_repo_dir(repo_dir)
        missing = [name for name in ("mambaglue", "mamba_ssm", "wildlife_tools") if not _module_spec_exists(name)]
        if missing:
            message = "MambaGlue setup is incomplete: missing import(s) " + ", ".join(missing) + "."
            if "wildlife_tools" in missing:
                message += (
                    " This audit uses wildlife_tools-backed feature extractors, so MambaGlue should run in the "
                    "workspace environment rather than the legacy matcher-py38 env."
                )
            if "mamba_ssm" in missing:
                message += " Install state-spaces/mamba into the same environment as torch before installing MambaGlue."
            raise RuntimeError(message)
        return MambaGlueAdapter(extras.matcher, device=device, variant=extras.mambaglue)
    if name == "jamma":
        return JamMaAdapter(extras.matcher, device=device, variant=extras.jamma)
    raise ValueError(f"Unsupported matcher.name={extras.matcher.name!r}")


def _build_pair_frame(pair_keys_set: set[int], *, n_items: int, image_ids: np.ndarray, identities: np.ndarray) -> pd.DataFrame:
    if not pair_keys_set:
        return pd.DataFrame(columns=["index_a", "index_b", "image_id_a", "image_id_b", "identity"])
    rows = []
    for key in sorted(int(x) for x in pair_keys_set):
        i = key // n_items
        j = key % n_items
        rows.append(
            {
                "index_a": i,
                "index_b": j,
                "image_id_a": image_ids[i],
                "image_id_b": image_ids[j],
                "identity": identities[i] if identities[i] == identities[j] else "",
            }
        )
    return pd.DataFrame(rows)


def _save_complementarity_artifacts(
    *,
    dataset_ctx: DatasetContext,
    control_result: dict[str, object],
    candidate_result: dict[str, object],
    compare_b: int,
    variant_name: str,
) -> dict[str, object]:
    b_eff = min(int(compare_b), int(candidate_result["max_b"]))
    control_pairs = np.asarray(control_result["shortlist_pair_sets"][b_eff]["one_way"], dtype=np.int32)
    candidate_pairs = np.asarray(candidate_result["shortlist_pair_sets"][b_eff]["one_way"], dtype=np.int32)
    control_keys = set(int(x) for x in pair_keys(control_pairs, len(dataset_ctx.eval_df)).tolist())
    candidate_keys = set(int(x) for x in pair_keys(candidate_pairs, len(dataset_ctx.eval_df)).tolist())
    added_keys = candidate_keys - control_keys
    added_true_keys = added_keys & dataset_ctx.true_pair_key_set
    prefix = _safe_variant_name(variant_name)
    all_added_path = dataset_ctx.dataset_dir / f"{prefix}_added_pairs_vs_global_b{b_eff:03d}.csv"
    added_true_path = dataset_ctx.dataset_dir / f"{prefix}_added_true_pairs_vs_global_b{b_eff:03d}.csv"
    _build_pair_frame(
        added_keys,
        n_items=len(dataset_ctx.eval_df),
        image_ids=dataset_ctx.image_ids,
        identities=dataset_ctx.identities,
    ).to_csv(all_added_path, index=False)
    true_pair_subset_frame(
        true_pairs=dataset_ctx.true_pairs,
        selected_pair_keys=added_true_keys,
        n_items=len(dataset_ctx.eval_df),
        image_ids=dataset_ctx.image_ids,
        identities=dataset_ctx.identities,
    ).to_csv(added_true_path, index=False)
    return {
        "b_effective": int(b_eff),
        "added_pairs": int(len(added_keys)),
        "added_true_pairs": int(len(added_true_keys)),
        "added_pairs_csv": str(all_added_path),
        "added_true_pairs_csv": str(added_true_path),
    }


def _summary_row(
    *,
    dataset_name: str,
    variant_name: str,
    result: dict[str, object],
    compare_b: int,
    runtime: dict[str, object] | None,
    control_result: dict[str, object] | None = None,
    complementarity: dict[str, object] | None = None,
) -> dict[str, object]:
    metrics = metrics_at_b(result, compare_b)
    row = {
        "dataset": dataset_name,
        "variant": variant_name,
        "b_effective": int(metrics["b_effective"]),
        "map_at_b": metrics["map"],
        "mean_query_recall_at_b": metrics["mean_query_recall"],
        "one_way_pair_recall_at_b": metrics["one_way_pair_recall"],
        "one_way_pair_precision_at_b": metrics["one_way_pair_precision"],
        "mutual_pair_recall_at_b": metrics["mutual_pair_recall"],
        "mutual_pair_precision_at_b": metrics["mutual_pair_precision"],
    }
    if runtime:
        row.update(
            {
                "runtime_total_seconds": runtime.get("total_seconds"),
                "runtime_prepare_seconds": runtime.get("matcher_prepare_seconds"),
                "runtime_pair_scoring_seconds": runtime.get("pair_scoring_seconds"),
                "runtime_pairs_per_second": runtime.get("pairs_per_second"),
            }
        )
    if control_result is not None:
        control_metrics = metrics_at_b(control_result, compare_b)
        row["delta_one_way_pair_recall_at_b"] = (
            None
            if row["one_way_pair_recall_at_b"] is None or control_metrics["one_way_pair_recall"] is None
            else float(row["one_way_pair_recall_at_b"]) - float(control_metrics["one_way_pair_recall"])
        )
        row["delta_map_at_b"] = (
            None
            if row["map_at_b"] is None or control_metrics["map"] is None
            else float(row["map_at_b"]) - float(control_metrics["map"])
        )
    if complementarity:
        row["added_pairs_vs_global_at_b"] = complementarity["added_pairs"]
        row["added_true_pairs_vs_global_at_b"] = complementarity["added_true_pairs"]
    return row


def _summary_markdown(summary: dict[str, object]) -> str:
    lines = [
        f"# Matcher Shortlist Audit: {summary['experiment_name']}",
        "",
        f"- Dataset: `{summary['dataset_name']}`",
        f"- Protocol: `{summary['protocol']}`",
        f"- Compare budget: `B={summary['compare_b']}`",
        f"- Matcher: `{summary['matcher_name']}`",
        "",
        "| Variant | One-way R@B | Mutual R@B | mAP@B | Delta R@B vs global | Added true pairs vs global | Runtime (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary["summary_table"]:
        lines.append(
            "| "
            f"{row['variant']} | {fmt_metric(row['one_way_pair_recall_at_b'])} | "
            f"{fmt_metric(row['mutual_pair_recall_at_b'])} | {fmt_metric(row['map_at_b'])} | "
            f"{fmt_metric(row.get('delta_one_way_pair_recall_at_b'))} | "
            f"{row.get('added_true_pairs_vs_global_at_b', 0)} | "
            f"{fmt_metric(row.get('runtime_total_seconds'))} |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    cfg, extras = _load_pipeline_and_extras(args.config)
    cfg.validate()
    set_seed(cfg.experiment.seed)
    if args.protocol is not None:
        extras.audit.protocol = str(args.protocol)
    if args.b_values is not None:
        extras.audit.b_values = [int(x) for x in args.b_values]
    if args.limit_items is not None:
        extras.audit.limit_items = int(args.limit_items)
    cache_dir = Path(args.preprocessed_cache_dir).expanduser() if args.preprocessed_cache_dir else None
    control_run_dir = Path(args.control_run_dir).expanduser() if args.control_run_dir else None
    output_root = Path(args.output_dir).expanduser() if args.output_dir else Path(cfg.logging.save_dir).expanduser()
    output_root.mkdir(parents=True, exist_ok=True)
    status = ExperimentStatusWriter(
        output_dir=output_root,
        experiment_name=str(cfg.experiment.name),
        config_path=str(Path(args.config).expanduser()),
    )
    status.write_started(message="Matcher shortlist audit started.", planned_datasets=cfg.data.datasets, datasets_total=1)
    summary_json_path = output_root / "summary.json"
    summary_table_path = output_root / "summary_table.csv"
    summary_md_path = output_root / "summary.md"
    try:
        if not cfg.data.datasets:
            raise RuntimeError("No datasets selected. Check config.data.datasets")
        if len(cfg.data.datasets) != 1:
            raise RuntimeError(f"This audit is Salamander-only by design; expected 1 dataset config, got {len(cfg.data.datasets)}.")

        dataset_name = str(cfg.data.datasets[0])
        if dataset_name != "SalamanderID2025":
            raise RuntimeError(f"Expected SalamanderID2025, got {dataset_name!r}")
        status.write_progress(
            phase="bootstrap",
            current_dataset=dataset_name,
            datasets_completed=0,
            datasets_total=1,
            selected_datasets=[dataset_name],
            message="Loading evaluation frame and building global control.",
        )
        dataset_obj = None
        split_info: dict[str, object]
        cache_summary: dict[str, object] = {}
        if cache_dir is None:
            dataset_obj, meta, _ = load_competition_metadata(cfg.data.root_dir)
            bundles = list_dataset_bundles(meta, include=cfg.data.datasets)
            if not bundles:
                raise RuntimeError("No dataset bundle metadata matched the selected config datasets.")
            bundle = bundles[0]
            eval_df, split_info = select_eval_frame(cfg, bundle, extras.audit.protocol)
            if eval_df.empty:
                raise RuntimeError(f"No evaluation rows found for {dataset_name} with protocol={extras.audit.protocol}.")
        else:
            from animalclef_pipeline.stages import resolve_global_view_modes

            view_modes = resolve_global_view_modes(cfg, dataset_name)
            if len(view_modes) != 1:
                raise RuntimeError(
                    "Preprocessed cache mode currently supports a single preprocessing view. "
                    f"Resolved views: {view_modes}"
                )
            if not cache_is_ready(cache_dir):
                raise FileNotFoundError(f"Preprocessed cache is not ready: {cache_dir}")
            eval_df = load_preprocessed_cache_manifest(cache_dir)
            cache_summary = load_preprocessed_cache_summary(cache_dir)
            split_info = {
                "protocol": str(extras.audit.protocol),
                "source": "preprocessed_cache",
                "cache_dir": str(cache_dir),
            }

        dataset_dir = output_root / dataset_name
        dataset_dir.mkdir(parents=True, exist_ok=True)
        max_k = max(int(cfg.retrieval.k), max(int(v) for v in extras.audit.b_values))
        b_values = normalize_b_values(list(extras.audit.b_values), max_k=max_k)
        compare_b = min(int(extras.audit.compare_b), max(b_values))
        dataset_ctx = _build_dataset_context(
            dataset_name=dataset_name,
            dataset_dir=dataset_dir,
            eval_df=eval_df,
            split_info=dict(split_info),
        )
        _write_eval_frame_artifact(dataset_dir, dataset_ctx.eval_df)
        control_t0 = time.perf_counter()
        control_similarity: np.ndarray | None = None
        if control_run_dir is None:
            from animalclef_pipeline.embed.pipeline import build_global_pipelines, compute_global_similarity
            from animalclef_pipeline.preprocess import build_orientation_row_transform
            from animalclef_pipeline.stages import resolve_global_view_modes, resolve_multiview_pool, run_embedding

            global_pipes = build_global_pipelines(cfg.global_model, device=cfg.runtime.device)
            view_modes = resolve_global_view_modes(cfg, dataset_name)
            pool_method = resolve_multiview_pool(cfg.preprocessing.multiview_pool)
            row_transform = build_orientation_row_transform(cfg.preprocessing, dataset_name, apply_to="global")
            if cache_dir is None:
                control_similarity = run_embedding(
                    cfg=cfg,
                    dataset_name=dataset_name,
                    meta_df=dataset_ctx.eval_df,
                    root=dataset_obj.root,
                    pipes=global_pipes,
                    view_modes=view_modes,
                    pool_method=pool_method,
                    row_transform=row_transform,
                )
            else:
                control_similarity, _ = compute_global_similarity(
                    dataset_ctx.eval_df,
                    root="",
                    pipes=global_pipes,
                    pre_transform=None,
                    row_transform=None,
                )
            control_knn, control_scores = build_knn_from_similarity(control_similarity, k=max_k)
            control_runtime = asdict(
                VariantRuntime(
                    variant=CONTROL_VARIANT_NAME,
                    total_seconds=float(time.perf_counter() - control_t0),
                    num_items=int(len(dataset_ctx.eval_df)),
                    num_pairs=int(len(dataset_ctx.eval_df) * max(0, len(dataset_ctx.eval_df) - 1) // 2),
                )
            )
        else:
            control_knn, control_scores, reused_control_runtime = _load_control_artifacts(
                control_run_dir=control_run_dir,
                dataset_name=dataset_name,
                expected_image_ids=dataset_ctx.image_ids,
            )
            control_runtime = dict(
                reused_control_runtime
                or asdict(
                    VariantRuntime(
                        variant=CONTROL_VARIANT_NAME,
                        total_seconds=float(time.perf_counter() - control_t0),
                        num_items=int(len(dataset_ctx.eval_df)),
                        num_pairs=int(len(dataset_ctx.eval_df) * max(0, len(dataset_ctx.eval_df) - 1) // 2),
                    )
                )
            )
            control_runtime["reused_from_run_dir"] = str(control_run_dir)
        control_result = evaluate_knn_variant(
            variant_name=CONTROL_VARIANT_NAME,
            dataset_dir=dataset_dir,
            dataset_name=dataset_name,
            knn_indices=control_knn,
            knn_scores=control_scores,
            b_values=b_values,
            label_ids=dataset_ctx.label_ids,
            image_ids=dataset_ctx.image_ids,
            identities=dataset_ctx.identities,
            per_query_positive_counts=dataset_ctx.per_query_positive_counts,
            true_pairs=dataset_ctx.true_pairs,
            true_pair_keys_arr=dataset_ctx.true_pair_keys_arr,
        )
        write_json(dataset_dir / f"{CONTROL_VARIANT_NAME}_runtime.json", control_runtime)
        summary_rows = [
            _summary_row(
                dataset_name=dataset_name,
                variant_name=CONTROL_VARIANT_NAME,
                result=control_result,
                compare_b=compare_b,
                runtime=control_runtime,
            )
        ]
        variant_details: dict[str, object] = {
            CONTROL_VARIANT_NAME: {
                "result": {
                    "query_metrics": control_result["query_metrics"],
                    "shortlist_rows": control_result["shortlist_rows"],
                    "artifacts": control_result["artifacts"],
                    "runtime": control_runtime,
                    "eval_frame_csv": str(dataset_dir / EVAL_FRAME_ARTIFACT_NAME),
                }
            }
        }
        adapter = _build_matcher_adapter(extras)
        if adapter is not None:
            status.write_progress(
                phase="matcher",
                current_dataset=dataset_name,
                datasets_completed=0,
                datasets_total=1,
                selected_datasets=[dataset_name],
                message=f"Preparing matcher inputs for {adapter.name}.",
            )
            image_prep_t0 = time.perf_counter()
            if cache_dir is None:
                eval_df_for_matcher, matcher_images = _build_preprocessed_images(
                    cfg=cfg,
                    dataset_name=dataset_name,
                    eval_df=dataset_ctx.eval_df,
                    root=dataset_obj.root,
                    limit_items=extras.audit.limit_items,
                    use_global_tta=bool(extras.audit.matcher_uses_global_tta),
                )
            else:
                eval_df_for_matcher = dataset_ctx.eval_df.copy()
                matcher_images = _load_cached_images(
                    eval_df_for_matcher,
                    use_global_tta=bool(extras.audit.matcher_uses_global_tta),
                )
            image_prep_seconds = time.perf_counter() - image_prep_t0
            if len(eval_df_for_matcher) != len(dataset_ctx.eval_df):
                if control_run_dir is not None:
                    raise RuntimeError(
                        "The matcher branch changed the evaluation frame after loading a reused control. "
                        "Rebuild the control and matcher branches with the same cache/limit settings."
                    )
                dataset_ctx = _build_dataset_context(
                    dataset_name=dataset_name,
                    dataset_dir=dataset_dir,
                    eval_df=eval_df_for_matcher,
                    split_info=dict(split_info),
                )
                _write_eval_frame_artifact(dataset_dir, dataset_ctx.eval_df)
                control_similarity = control_similarity[: len(eval_df_for_matcher), : len(eval_df_for_matcher)]
                control_knn, control_scores = build_knn_from_similarity(control_similarity, k=max_k)
                control_result = evaluate_knn_variant(
                    variant_name=CONTROL_VARIANT_NAME,
                    dataset_dir=dataset_dir,
                    dataset_name=dataset_name,
                    knn_indices=control_knn,
                    knn_scores=control_scores,
                    b_values=b_values,
                    label_ids=dataset_ctx.label_ids,
                    image_ids=dataset_ctx.image_ids,
                    identities=dataset_ctx.identities,
                    per_query_positive_counts=dataset_ctx.per_query_positive_counts,
                    true_pairs=dataset_ctx.true_pairs,
                    true_pair_keys_arr=dataset_ctx.true_pair_keys_arr,
                )
                summary_rows[0] = _summary_row(
                    dataset_name=dataset_name,
                    variant_name=CONTROL_VARIANT_NAME,
                    result=control_result,
                    compare_b=compare_b,
                    runtime=control_runtime,
                )
                variant_details[CONTROL_VARIANT_NAME] = {
                    "result": {
                        "query_metrics": control_result["query_metrics"],
                        "shortlist_rows": control_result["shortlist_rows"],
                        "artifacts": control_result["artifacts"],
                        "runtime": control_runtime,
                        "eval_frame_csv": str(dataset_dir / EVAL_FRAME_ARTIFACT_NAME),
                    }
                }
            status.write_progress(
                phase="matcher",
                current_dataset=dataset_name,
                datasets_completed=0,
                datasets_total=1,
                selected_datasets=[dataset_name],
                message=f"Computing full NxN {adapter.name} score matrix.",
            )
            matcher_similarity, matcher_runtime = adapter.compute_similarity_matrix(matcher_images)
            matcher_runtime["image_prep_seconds"] = float(image_prep_seconds)
            matcher_runtime["total_seconds"] = float(matcher_runtime.get("total_seconds", 0.0) + image_prep_seconds)
            write_json(dataset_dir / f"{adapter.name}_runtime.json", matcher_runtime)
            if extras.audit.save_score_matrices:
                np.save(dataset_dir / f"{adapter.name}_similarity.npy", matcher_similarity)
            matcher_knn, matcher_scores = build_knn_from_similarity(matcher_similarity, k=max_k)
            matcher_result = evaluate_knn_variant(
                variant_name=adapter.name,
                dataset_dir=dataset_dir,
                dataset_name=dataset_name,
                knn_indices=matcher_knn,
                knn_scores=matcher_scores,
                b_values=b_values,
                label_ids=dataset_ctx.label_ids,
                image_ids=dataset_ctx.image_ids,
                identities=dataset_ctx.identities,
                per_query_positive_counts=dataset_ctx.per_query_positive_counts,
                true_pairs=dataset_ctx.true_pairs,
                true_pair_keys_arr=dataset_ctx.true_pair_keys_arr,
            )
            matcher_complementarity = _save_complementarity_artifacts(
                dataset_ctx=dataset_ctx,
                control_result=control_result,
                candidate_result=matcher_result,
                compare_b=compare_b,
                variant_name=adapter.name,
            )
            summary_rows.append(
                _summary_row(
                    dataset_name=dataset_name,
                    variant_name=adapter.name,
                    result=matcher_result,
                    compare_b=compare_b,
                    runtime=matcher_runtime,
                    control_result=control_result,
                    complementarity=matcher_complementarity,
                )
            )
            variant_details[adapter.name] = {
                "result": {
                    "query_metrics": matcher_result["query_metrics"],
                    "shortlist_rows": matcher_result["shortlist_rows"],
                    "artifacts": matcher_result["artifacts"],
                    "runtime": matcher_runtime,
                    "complementarity": matcher_complementarity,
                }
            }
            if _safe_variant_name(extras.matcher.combine_mode) == "rrf":
                fused_name = f"{adapter.name}_rrf"
                fused_score = _rrf_score_matrix_from_knn(control_knn, n_items=len(dataset_ctx.eval_df), rrf_k=extras.audit.rrf_k)
                fused_score += _rrf_score_matrix_from_knn(matcher_knn, n_items=len(dataset_ctx.eval_df), rrf_k=extras.audit.rrf_k)
                np.fill_diagonal(fused_score, -np.inf)
                fused_knn, fused_scores = _topk_from_score_matrix(fused_score, k=max_k)
                fused_result = evaluate_knn_variant(
                    variant_name=fused_name,
                    dataset_dir=dataset_dir,
                    dataset_name=dataset_name,
                    knn_indices=fused_knn,
                    knn_scores=fused_scores,
                    b_values=b_values,
                    label_ids=dataset_ctx.label_ids,
                    image_ids=dataset_ctx.image_ids,
                    identities=dataset_ctx.identities,
                    per_query_positive_counts=dataset_ctx.per_query_positive_counts,
                    true_pairs=dataset_ctx.true_pairs,
                    true_pair_keys_arr=dataset_ctx.true_pair_keys_arr,
                )
                fused_runtime = dict(matcher_runtime)
                fused_runtime["variant"] = fused_name
                fused_runtime["rrf_k"] = int(extras.audit.rrf_k)
                write_json(dataset_dir / f"{fused_name}_runtime.json", fused_runtime)
                fused_complementarity = _save_complementarity_artifacts(
                    dataset_ctx=dataset_ctx,
                    control_result=control_result,
                    candidate_result=fused_result,
                    compare_b=compare_b,
                    variant_name=fused_name,
                )
                summary_rows.append(
                    _summary_row(
                        dataset_name=dataset_name,
                        variant_name=fused_name,
                        result=fused_result,
                        compare_b=compare_b,
                        runtime=fused_runtime,
                        control_result=control_result,
                        complementarity=fused_complementarity,
                    )
                )
                variant_details[fused_name] = {
                    "result": {
                        "query_metrics": fused_result["query_metrics"],
                        "shortlist_rows": fused_result["shortlist_rows"],
                        "artifacts": fused_result["artifacts"],
                        "runtime": fused_runtime,
                        "complementarity": fused_complementarity,
                    }
                }
        summary = {
            "experiment_name": str(cfg.experiment.name),
            "dataset_name": dataset_name,
            "config_path": str(Path(args.config).expanduser()),
            "output_dir": str(output_root),
            "protocol": extras.audit.protocol,
            "compare_b": int(compare_b),
            "matcher_name": _safe_variant_name(extras.matcher.name),
            "matcher_combine_mode": _safe_variant_name(extras.matcher.combine_mode),
            "split_info": dataset_ctx.split_info,
            "audit": asdict(extras.audit),
            "matcher": asdict(extras.matcher),
            "mambaglue": asdict(extras.mambaglue),
            "jamma": asdict(extras.jamma),
            "documentation_notes": {
                "mambaglue": "docs/references/literature/retrieval/mambaglue.md",
                "jamma": "docs/references/literature/retrieval/jamma.md",
            },
            "control_run_dir": str(control_run_dir) if control_run_dir is not None else None,
            "preprocessed_cache": {
                "enabled": cache_dir is not None,
                "cache_dir": str(cache_dir) if cache_dir is not None else None,
                "cache_summary": cache_summary,
            },
            "summary_table": summary_rows,
            "variants": variant_details,
        }
        write_json(summary_json_path, summary)
        pd.DataFrame(summary_rows).to_csv(summary_table_path, index=False)
        summary_md_path.write_text(_summary_markdown(summary), encoding="utf-8")
        status.write_final(
            state="succeeded",
            phase="finalizing",
            datasets_completed=1,
            datasets_total=1,
            current_dataset=dataset_name,
            selected_datasets=[dataset_name],
            summary_path=summary_json_path,
            submission_path=None,
            registry_path=None,
            partial_submission=False,
            message="Matcher shortlist audit completed successfully.",
        )
        status.write_review_bundle(
            state="succeeded",
            selected_datasets=[dataset_name],
            summary_path=summary_json_path,
            submission_path=None,
            registry_path=None,
            partial_submission=False,
            expect_summary=True,
            expect_submission=False,
            expect_registry=False,
        )
        _log(f"Wrote matcher shortlist audit summary: {summary_json_path}")
    except Exception as exc:
        status.write_final(
            state="failed",
            phase="matcher",
            datasets_completed=0,
            datasets_total=1,
            current_dataset="SalamanderID2025",
            selected_datasets=["SalamanderID2025"],
            summary_path=summary_json_path if summary_json_path.exists() else None,
            submission_path=None,
            registry_path=None,
            partial_submission=False,
            error={"type": exc.__class__.__name__, "message": str(exc)},
            message="Matcher shortlist audit terminated with an exception.",
        )
        status.write_review_bundle(
            state="failed",
            selected_datasets=["SalamanderID2025"],
            summary_path=summary_json_path if summary_json_path.exists() else None,
            submission_path=None,
            registry_path=None,
            partial_submission=False,
            error={"type": exc.__class__.__name__, "message": str(exc)},
            expect_summary=summary_json_path.exists(),
            expect_submission=False,
            expect_registry=False,
        )
        raise


if __name__ == "__main__":
    main()
