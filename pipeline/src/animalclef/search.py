"""Lightweight Bayesian suggestion helpers for cached threshold sweeps.

This keeps the expensive part honest and off the login node: candidate *evaluation*
still happens through the cached sbatch sweep job. The search step is just a
small surrogate model over prior JSONL results.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

LYNX_SPECIES = "LynxID2025"
LYNX_SEARCH_SPACE: dict[str, tuple[float, float]] = {
    "tau_core": (0.84, 0.92),
    "tau_expand": (0.78, 0.86),
    "leiden_resolution": (0.001, 0.01),
    "leiden_edge_floor": (0.70, 0.78),
    "known_attach_p": (0.90, 0.94),
    "known_attach_margin": (0.01, 0.04),
    "known_attach_support": (1.0, 3.0),
    "min_common_nbrs": (1.0, 3.0),
}
LYNX_INT_KEYS = {"known_attach_support", "min_common_nbrs"}
LYNX_ORIGINAL_ANCHOR: dict[str, Any] = {
    "tau_core": 0.93,
    "tau_expand": 0.88,
    "leiden_resolution": 0.02,
    "leiden_edge_floor": 0.82,
    "known_attach_p": 0.94,
    "known_attach_margin": 0.04,
    "known_attach_support": 2,
    "min_common_nbrs": 2,
}


def load_search_results(
    results_path: Path | str,
    *,
    required_seed_count: int | None = None,
) -> list[dict[str, Any]]:
    """Load cached threshold-sweep JSONL results, optionally filtering by seed count."""
    path = Path(results_path)
    rows: list[dict[str, Any]] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if required_seed_count is not None:
                if int(row.get("leiden_seed_count", 0)) != int(required_seed_count):
                    continue
            rows.append(row)
    if not rows:
        raise ValueError(f"No sweep results found in {path}")
    return rows


def lynx_config_from_result(result: dict[str, Any]) -> dict[str, Any]:
    cfg = (result.get("effective_config", {}) or {}).get(LYNX_SPECIES, {}) or {}
    if not cfg:
        raise ValueError("Result is missing effective Lynx config")
    return cfg


def encode_lynx_config(cfg: dict[str, Any]) -> np.ndarray:
    """Map a Lynx config into [0, 1]^d for GP fitting."""
    values = []
    for key, (lo, hi) in LYNX_SEARCH_SPACE.items():
        raw = float(cfg[key])
        raw = min(max(raw, lo), hi)
        values.append((raw - lo) / (hi - lo) if hi > lo else 0.0)
    return np.asarray(values, dtype=np.float64)


def decode_lynx_point(point: np.ndarray) -> dict[str, Any]:
    """Map a normalized point back into a concrete Lynx config override."""
    out: dict[str, Any] = {}
    for idx, (key, (lo, hi)) in enumerate(LYNX_SEARCH_SPACE.items()):
        val = float(lo + np.clip(point[idx], 0.0, 1.0) * (hi - lo))
        if key in LYNX_INT_KEYS:
            out[key] = int(round(val))
        else:
            out[key] = round(val, 6)
    return out


def config_signature(cfg: dict[str, Any]) -> tuple[Any, ...]:
    sig = []
    for key in LYNX_SEARCH_SPACE:
        val = cfg[key]
        if key in LYNX_INT_KEYS:
            sig.append(int(val))
        else:
            sig.append(round(float(val), 6))
    return tuple(sig)


def expected_improvement(
    mean: np.ndarray,
    std: np.ndarray,
    *,
    best: float,
    xi: float = 0.002,
) -> np.ndarray:
    """Expected improvement for maximization."""
    mean = np.asarray(mean, dtype=np.float64)
    std = np.asarray(std, dtype=np.float64)
    safe_std = np.maximum(std, 1e-9)
    improvement = mean - best - xi
    z = improvement / safe_std
    return improvement * norm.cdf(z) + safe_std * norm.pdf(z)


def stable_candidate_name(prefix: str, cfg: dict[str, Any]) -> str:
    payload = json.dumps(config_signature(cfg))
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:8]
    return f"{prefix}-{digest}"


def suggest_lynx_candidates(
    results_path: Path | str,
    *,
    batch_size: int = 8,
    sample_size: int = 4096,
    seed: int = 42,
    include_baseline: bool = True,
    include_anchor: bool = True,
    required_seed_count: int | None = None,
) -> list[dict[str, Any]]:
    """Suggest a batch of Lynx-focused candidates from prior results."""
    rows = load_search_results(
        results_path,
        required_seed_count=required_seed_count,
    )
    seen: set[tuple[Any, ...]] = set()
    obs_x: list[np.ndarray] = []
    obs_y: list[float] = []
    best_cfg: dict[str, Any] | None = None
    best_y = float("-inf")

    for row in rows:
        cfg = lynx_config_from_result(row)
        sig = config_signature(cfg)
        if sig in seen:
            continue
        seen.add(sig)
        obs_x.append(encode_lynx_config(cfg))
        y = float(row["ari_mean"])
        obs_y.append(y)
        if y > best_y:
            best_y = y
            best_cfg = cfg

    if not obs_x or best_cfg is None:
        raise ValueError("Need at least one observed result before suggesting")

    rng = np.random.default_rng(seed)
    candidates: list[dict[str, Any]] = []
    if include_baseline:
        candidates.append({"name": "baseline-prod-config"})
    if include_anchor:
        candidates.append(
            {
                "name": "anchor-2026-04-18",
                "species": {LYNX_SPECIES: dict(LYNX_ORIGINAL_ANCHOR)},
            }
        )

    if len(obs_x) < 3:
        center = encode_lynx_config(best_cfg)
        raw_points = np.clip(
            rng.normal(
                loc=center, scale=0.12, size=(sample_size, len(LYNX_SEARCH_SPACE))
            ),
            0.0,
            1.0,
        )
    else:
        x = np.vstack(obs_x)
        y = np.asarray(obs_y, dtype=np.float64)
        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(nu=2.5) + WhiteKernel(
            noise_level=1e-5, noise_level_bounds=(1e-8, 1e-1)
        )
        gp = GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=True,
            random_state=seed,
            n_restarts_optimizer=4,
        )
        gp.fit(x, y)

        random_points = rng.uniform(0.0, 1.0, size=(sample_size // 2, x.shape[1]))
        best_center = encode_lynx_config(best_cfg)
        local_points = np.clip(
            rng.normal(
                loc=best_center,
                scale=0.08,
                size=(sample_size - len(random_points), x.shape[1]),
            ),
            0.0,
            1.0,
        )
        raw_points = np.vstack([random_points, local_points])
        mean, std = gp.predict(raw_points, return_std=True)
        order = np.argsort(-expected_improvement(mean, std, best=best_y))
        raw_points = raw_points[order]

    for point in raw_points:
        cfg = decode_lynx_point(point)
        sig = config_signature(cfg)
        if sig in seen:
            continue
        seen.add(sig)
        candidates.append(
            {
                "name": stable_candidate_name("lynx-bayes", cfg),
                "species": {LYNX_SPECIES: cfg},
            }
        )
        if len(candidates) >= batch_size + int(include_baseline) + int(include_anchor):
            break

    return candidates


def write_candidates_jsonl(
    candidates: list[dict[str, Any]], output_path: Path | str
) -> None:
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for candidate in candidates:
            f.write(json.dumps(candidate, sort_keys=True) + "\n")
