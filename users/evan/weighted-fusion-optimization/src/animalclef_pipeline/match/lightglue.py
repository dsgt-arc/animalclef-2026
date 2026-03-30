from __future__ import annotations

from collections.abc import Sequence
from typing import Any
import warnings

import numpy as np


SUPPORTED_CONFIDENCE_FEATURES = {"sum_confidence", "mean_confidence"}


def normalize_confidence_features(features: Sequence[str] | None) -> tuple[str, ...]:
    normalized: list[str] = []
    seen: set[str] = set()
    for value in features or ():
        key = str(value).strip().lower()
        if not key:
            continue
        if key not in SUPPORTED_CONFIDENCE_FEATURES:
            raise ValueError(
                "Unsupported confidence feature "
                f"{value!r}. Supported: {sorted(SUPPORTED_CONFIDENCE_FEATURES)}"
            )
        if key in seen:
            continue
        seen.add(key)
        normalized.append(key)
    return tuple(normalized)


class CollectCountsAndConfidence:
    def __init__(
        self,
        *,
        thresholds: Sequence[float],
        confidence_features: Sequence[str] = (),
        grid_dtype: str = "float16",
        **_: Any,
    ) -> None:
        self.thresholds = tuple(float(x) for x in thresholds)
        self.confidence_features = normalize_confidence_features(confidence_features)
        self.grid_dtype = grid_dtype
        self.grid_shape: tuple[int, int] | None = None
        self.data: dict[Any, Any] | None = None

    def _payload_keys(self) -> list[Any]:
        return [*self.thresholds, *self.confidence_features]

    def init_store(self, grid_shape: tuple[int, int] | None = None) -> None:
        self.grid_shape = grid_shape
        if grid_shape is not None:
            self.data = {
                key: np.full(grid_shape, np.nan, dtype=self.grid_dtype)
                for key in self._payload_keys()
            }
            return

        self.data = {"idx0": [], "idx1": []}
        for key in self._payload_keys():
            self.data[key] = []

    def add(self, results_list: list[dict[str, Any]]) -> None:
        assert self.data is not None
        for item in results_list:
            i0 = int(item["idx0"])
            i1 = int(item["idx1"])
            scores = np.asarray(item.get("scores", ()), dtype=np.float32).reshape(-1)
            sum_confidence = float(scores.sum()) if scores.size else 0.0
            mean_confidence = float(scores.mean()) if scores.size else 0.0

            if self.grid_shape is not None:
                for threshold in self.thresholds:
                    self.data[threshold][i0, i1] = float(np.sum(scores > threshold))
                if "sum_confidence" in self.confidence_features:
                    self.data["sum_confidence"][i0, i1] = sum_confidence
                if "mean_confidence" in self.confidence_features:
                    self.data["mean_confidence"][i0, i1] = mean_confidence
                continue

            self.data["idx0"].append(i0)
            self.data["idx1"].append(i1)
            for threshold in self.thresholds:
                self.data[threshold].append(float(np.sum(scores > threshold)))
            if "sum_confidence" in self.confidence_features:
                self.data["sum_confidence"].append(sum_confidence)
            if "mean_confidence" in self.confidence_features:
                self.data["mean_confidence"].append(mean_confidence)

    def process_results(self) -> Any:
        assert self.data is not None
        payload_keys = self._payload_keys()
        if self.grid_shape is not None and len(payload_keys) == 1:
            return self.data[payload_keys[0]]
        return self.data


def build_wildlife_counts_collector(
    count_thresholds: Sequence[float],
    *,
    confidence_features: Sequence[str] | None = None,
) -> Any:
    normalized_features = normalize_confidence_features(confidence_features)
    if normalized_features:
        return CollectCountsAndConfidence(
            thresholds=tuple(float(x) for x in count_thresholds),
            confidence_features=normalized_features,
        )

    from wildlife_tools.similarity import CollectCounts

    return CollectCounts(thresholds=tuple(float(x) for x in count_thresholds))


def build_wildlife_lightglue_matcher(
    *,
    features: str,
    device: str,
    batch_size: int,
    num_workers: int,
    count_thresholds: Sequence[float],
    confidence_features: Sequence[str] | None = None,
    init_threshold: float = 0.1,
    collector: Any | None = None,
) -> Any:
    from wildlife_tools.similarity import MatchLightGlue

    effective_collector = collector or build_wildlife_counts_collector(
        count_thresholds,
        confidence_features=confidence_features,
    )
    return MatchLightGlue(
        features=str(features),
        init_threshold=float(init_threshold),
        batch_size=int(batch_size),
        num_workers=int(num_workers),
        collector=effective_collector,
        tqdm_silent=False,
        device=str(device),
    )


def build_kornia_lightglue_matcher(
    features: str,
    *,
    device: str,
    params: dict[str, Any] | None = None,
    compile_enabled: bool = False,
    compile_mode: str = "reduce-overhead",
    compile_static_lengths: Sequence[int] = (256, 512, 768, 1024, 1280, 1536),
) -> Any:
    import kornia.feature as KF

    feature_name = str(features)
    matcher_params = dict(params or {})
    attempts = [
        lambda: KF.LightGlueMatcher(feature_name=feature_name, params=matcher_params),
        lambda: KF.LightGlueMatcher(feature_name, params=matcher_params),
        lambda: KF.LightGlueMatcher(features=feature_name, params=matcher_params),
        lambda: KF.LightGlueMatcher(feature_name=feature_name),
        lambda: KF.LightGlueMatcher(feature_name),
        lambda: KF.LightGlueMatcher(features=feature_name),
    ]
    last_error: TypeError | None = None
    matcher = None
    for build in attempts:
        try:
            matcher = build()
            break
        except TypeError as exc:
            last_error = exc
    if matcher is None:
        assert last_error is not None
        raise last_error
    if hasattr(matcher, "to"):
        matcher = matcher.to(device)
    if hasattr(matcher, "eval"):
        matcher = matcher.eval()
    if compile_enabled and not str(device).lower().startswith("cuda"):
        warnings.warn(
            f"Kornia LightGlue compile requested on non-CUDA device '{device}'; continuing without compile.",
            stacklevel=2,
        )
    elif compile_enabled:
        compile_target = getattr(matcher, "matcher", matcher)
        if hasattr(compile_target, "compile"):
            try:
                compile_target.compile(
                    mode=str(compile_mode),
                    static_lengths=tuple(int(x) for x in compile_static_lengths),
                )
            except TypeError:
                try:
                    compile_target.compile(mode=str(compile_mode))
                except Exception as exc:  # pragma: no cover - defensive fallback
                    warnings.warn(
                        f"Kornia LightGlue compile requested but unavailable: {exc}",
                        stacklevel=2,
                    )
            except Exception as exc:  # pragma: no cover - defensive fallback
                warnings.warn(
                    f"Kornia LightGlue compile requested but unavailable: {exc}",
                    stacklevel=2,
                )
        else:
            warnings.warn(
                "Kornia LightGlue compile requested, but the matcher does not expose compile(); continuing without it.",
                stacklevel=2,
            )
    return matcher
