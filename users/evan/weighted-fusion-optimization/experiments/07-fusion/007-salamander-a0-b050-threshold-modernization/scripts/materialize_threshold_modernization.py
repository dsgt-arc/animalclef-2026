#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import yaml


PHASES = {
    "route_surface",
    "budget_surface",
    "core4_fusion",
    "learned_fusion",
}
THRESHOLD_FAMILIES = {"single", "multi", "multi_soft"}
SUPPORTED_SCORE_MODES = {"matches", "match_ratio"}
SUPPORTED_CALIBRATION_METHODS = {"none", "platt", "isotonic"}
SUPPORTED_FUSION_METHODS = {"equal_average", "linear", "logistic", "xgboost"}

DEFAULT_MULTI_THRESHOLDS = [0.15, 0.25, 0.35, 0.50, 0.70]
DEFAULT_BUDGET_VARIANTS = ["le384_kp1024", "le448_kp1536", "le448_kp2048"]
DEFAULT_FUSION_METHODS = ["equal_average", "linear"]
DEFAULT_LEARNED_METHODS = ["logistic", "xgboost"]
CORE4_CHANNELS = ["wt_aliked_lg", "wt_disk_lg", "wt_sift_lg", "wt_superpoint_lg"]


def parse_args() -> argparse.Namespace:
    default_experiment_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Materialize Salamander B50 threshold-modernization configs")
    parser.add_argument(
        "--experiment-dir",
        type=str,
        default=str(default_experiment_dir),
        help="Experiment root used to resolve the pinned base config.",
    )
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--phase", type=str, required=True, help=f"One of: {sorted(PHASES)}")
    parser.add_argument(
        "--route-channel",
        type=str,
        default="wt_aliked_lg",
        help="Single wildlife-tools channel used for route_surface and budget_surface.",
    )
    parser.add_argument(
        "--multi-thresholds-csv",
        type=str,
        default=",".join(str(x) for x in DEFAULT_MULTI_THRESHOLDS),
        help="Comma-separated threshold ladder for the multi-threshold family.",
    )
    parser.add_argument(
        "--budget-variants-csv",
        type=str,
        default=",".join(DEFAULT_BUDGET_VARIANTS),
        help="Comma-separated local budget ids for budget_surface.",
    )
    parser.add_argument(
        "--fusion-methods-csv",
        type=str,
        default=",".join(DEFAULT_FUSION_METHODS),
        help="Comma-separated fusion methods for core4_fusion.",
    )
    parser.add_argument(
        "--learned-methods-csv",
        type=str,
        default=",".join(DEFAULT_LEARNED_METHODS),
        help="Comma-separated learned fusion methods for learned_fusion.",
    )
    parser.add_argument(
        "--anchor-score-mode",
        type=str,
        default="matches",
        help="Carry-forward score mode for budget_surface, core4_fusion, and learned_fusion.",
    )
    parser.add_argument(
        "--anchor-calibration",
        type=str,
        default="platt",
        help="Carry-forward calibration method for later phases.",
    )
    parser.add_argument(
        "--anchor-threshold-family",
        type=str,
        default="multi",
        help="Carry-forward threshold family for later phases.",
    )
    parser.add_argument(
        "--anchor-local-resize-long-edge",
        type=int,
        default=384,
        help="Carry-forward local resize long edge for core4_fusion and learned_fusion.",
    )
    parser.add_argument(
        "--anchor-local-max-kp",
        type=int,
        default=1024,
        help="Carry-forward local max keypoints for core4_fusion and learned_fusion.",
    )
    parser.add_argument(
        "--experiment-prefix",
        type=str,
        default="007-sal28",
        help="Prefix used in generated run names.",
    )
    parser.add_argument(
        "--save-dir-root",
        type=str,
        default="experiments/07-fusion/007-salamander-a0-b050-threshold-modernization/artifacts/cross_val",
        help="logging.save_dir root recorded inside generated configs.",
    )
    return parser.parse_args()


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise TypeError(f"Expected mapping at {path}, got {type(data).__name__}")
    return data


def _write_yaml(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)


def _parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in str(raw).split(",") if item.strip()]


def _parse_float_csv(raw: str) -> list[float]:
    values = [float(item) for item in _parse_csv(raw)]
    if not values:
        raise ValueError("Expected at least one threshold value.")
    return values


def _validate_phase(value: str) -> str:
    phase = str(value).strip().lower()
    if phase not in PHASES:
        raise ValueError(f"Unsupported phase {value!r}. Supported: {sorted(PHASES)}")
    return phase


def _validate_threshold_family(value: str) -> str:
    family = str(value).strip().lower()
    if family not in THRESHOLD_FAMILIES:
        raise ValueError(
            f"Unsupported threshold family {value!r}. Supported: {sorted(THRESHOLD_FAMILIES)}"
        )
    return family


def _validate_score_mode(value: str) -> str:
    mode = str(value).strip().lower()
    if mode not in SUPPORTED_SCORE_MODES:
        raise ValueError(f"Unsupported score mode {value!r}. Supported: {sorted(SUPPORTED_SCORE_MODES)}")
    return mode


def _validate_calibration_method(value: str) -> str:
    method = str(value).strip().lower()
    if method not in SUPPORTED_CALIBRATION_METHODS:
        raise ValueError(
            f"Unsupported calibration method {value!r}. Supported: {sorted(SUPPORTED_CALIBRATION_METHODS)}"
        )
    return method


def _validate_fusion_method_list(values: list[str]) -> list[str]:
    if not values:
        raise ValueError("At least one fusion method is required.")
    normalized = [str(value).strip().lower() for value in values]
    unknown = sorted(set(normalized) - SUPPORTED_FUSION_METHODS)
    if unknown:
        raise ValueError(f"Unsupported fusion methods: {unknown}. Supported: {sorted(SUPPORTED_FUSION_METHODS)}")
    if len(normalized) != len(set(normalized)):
        raise ValueError("Duplicate fusion methods are not allowed.")
    return normalized


def _parse_budget_variant(value: str) -> tuple[int, int]:
    token = str(value).strip().lower()
    if not token.startswith("le") or "_kp" not in token:
        raise ValueError(f"Unsupported budget variant {value!r}. Expected form like 'le448_kp1536'.")
    left, right = token.split("_kp", 1)
    return int(left[2:]), int(right)


def _thresholds_for_family(family: str, multi_thresholds: list[float]) -> list[float]:
    return [0.3] if family == "single" else list(multi_thresholds)


def _confidence_features_for_family(family: str) -> list[str]:
    return ["sum_confidence", "mean_confidence"] if family == "multi_soft" else []


def _set_local_channels(cfg: dict[str, Any], wildlife_channels: list[str]) -> None:
    local = cfg["local"]
    local["wildlife_tools_channels"] = list(wildlife_channels)
    local["kornia_channels"] = []
    local["enable_loftr"] = any("loftr" in channel for channel in wildlife_channels)


def _apply_route(
    cfg: dict[str, Any],
    *,
    score_mode: str,
    calibration_method: str,
    threshold_family: str,
    multi_thresholds: list[float],
) -> None:
    local = cfg["local"]
    fusion = cfg["fusion"]
    calibration = cfg["calibration"]

    local["match_score_mode"] = score_mode
    local["count_thresholds"] = _thresholds_for_family(threshold_family, multi_thresholds)
    local["confidence_features"] = _confidence_features_for_family(threshold_family)
    calibration["method"] = calibration_method

    if calibration_method == "none":
        fusion["uncalibrated_local_normalization"] = "rank" if score_mode == "match_ratio" else "none"
    else:
        fusion["uncalibrated_local_normalization"] = "none"


def _apply_local_budget(cfg: dict[str, Any], *, long_edge: int, max_kp: int) -> None:
    local = cfg["local"]
    local["local_resize_long_edge"] = int(long_edge)
    local["local_max_kp"] = int(max_kp)


def _apply_common_run_fields(
    cfg: dict[str, Any],
    *,
    run_name: str,
    output_dir: str,
) -> None:
    cfg["experiment"]["name"] = run_name
    cfg["logging"]["save_dir"] = output_dir


def _make_variant(
    cfg: dict[str, Any],
    *,
    run_name: str,
    output_dir: str,
    notes: dict[str, Any],
) -> dict[str, Any]:
    _apply_common_run_fields(cfg, run_name=run_name, output_dir=output_dir)
    return {
        "run_name": run_name,
        "output_dir": output_dir,
        "notes": notes,
        "config": cfg,
    }


def build_route_surface_variants(
    *,
    base_cfg: dict[str, Any],
    save_dir_root: str,
    experiment_prefix: str,
    route_channel: str,
    multi_thresholds: list[float],
) -> list[dict[str, Any]]:
    variants: list[dict[str, Any]] = []
    route_specs = [
        ("s030-ratio-none", "single", "match_ratio", "none"),
        ("s030-ratio-platt", "single", "match_ratio", "platt"),
        ("s030-matches-platt", "single", "matches", "platt"),
        ("multi-ratio-platt", "multi", "match_ratio", "platt"),
        ("multi-matches-platt", "multi", "matches", "platt"),
        ("multi-soft-ratio-platt", "multi_soft", "match_ratio", "platt"),
        ("multi-soft-matches-platt", "multi_soft", "matches", "platt"),
        ("multi-ratio-isotonic", "multi", "match_ratio", "isotonic"),
        ("multi-matches-isotonic", "multi", "matches", "isotonic"),
    ]
    for route_id, family, score_mode, calibration_method in route_specs:
        cfg = copy.deepcopy(base_cfg)
        _set_local_channels(cfg, [route_channel])
        _apply_route(
            cfg,
            score_mode=score_mode,
            calibration_method=calibration_method,
            threshold_family=family,
            multi_thresholds=multi_thresholds,
        )
        cfg["fusion"]["method"] = "equal_average"
        cfg["fusion"]["optimizer"] = "powell"
        cfg["clustering"]["method"] = "components"
        run_name = f"{experiment_prefix}-route-{route_id}-components"
        output_dir = f"{save_dir_root}/route_surface/{run_name}"
        variants.append(
            _make_variant(
                cfg,
                run_name=run_name,
                output_dir=output_dir,
                notes={
                    "phase": "route_surface",
                    "route_id": route_id,
                    "threshold_family": family,
                    "score_mode": score_mode,
                    "calibration_method": calibration_method,
                    "wildlife_channels": [route_channel],
                },
            )
        )
    return variants


def build_budget_surface_variants(
    *,
    base_cfg: dict[str, Any],
    save_dir_root: str,
    experiment_prefix: str,
    route_channel: str,
    multi_thresholds: list[float],
    budget_variants: list[str],
    anchor_score_mode: str,
    anchor_calibration: str,
    anchor_threshold_family: str,
) -> list[dict[str, Any]]:
    variants: list[dict[str, Any]] = []
    for budget_id in budget_variants:
        long_edge, max_kp = _parse_budget_variant(budget_id)
        cfg = copy.deepcopy(base_cfg)
        _set_local_channels(cfg, [route_channel])
        _apply_route(
            cfg,
            score_mode=anchor_score_mode,
            calibration_method=anchor_calibration,
            threshold_family=anchor_threshold_family,
            multi_thresholds=multi_thresholds,
        )
        _apply_local_budget(cfg, long_edge=long_edge, max_kp=max_kp)
        cfg["fusion"]["method"] = "equal_average"
        cfg["fusion"]["optimizer"] = "powell"
        cfg["clustering"]["method"] = "components"
        run_name = f"{experiment_prefix}-budget-{budget_id}-{anchor_threshold_family}-{anchor_score_mode}-{anchor_calibration}"
        output_dir = f"{save_dir_root}/budget_surface/{run_name}"
        variants.append(
            _make_variant(
                cfg,
                run_name=run_name,
                output_dir=output_dir,
                notes={
                    "phase": "budget_surface",
                    "budget_id": budget_id,
                    "threshold_family": anchor_threshold_family,
                    "score_mode": anchor_score_mode,
                    "calibration_method": anchor_calibration,
                    "wildlife_channels": [route_channel],
                },
            )
        )
    return variants


def build_core4_fusion_variants(
    *,
    base_cfg: dict[str, Any],
    save_dir_root: str,
    experiment_prefix: str,
    multi_thresholds: list[float],
    fusion_methods: list[str],
    anchor_score_mode: str,
    anchor_calibration: str,
    anchor_threshold_family: str,
    anchor_local_resize_long_edge: int,
    anchor_local_max_kp: int,
) -> list[dict[str, Any]]:
    variants: list[dict[str, Any]] = []

    # Single-threshold control under the same score mode and calibration.
    control_cfg = copy.deepcopy(base_cfg)
    _set_local_channels(control_cfg, CORE4_CHANNELS)
    _apply_route(
        control_cfg,
        score_mode=anchor_score_mode,
        calibration_method=anchor_calibration,
        threshold_family="single",
        multi_thresholds=multi_thresholds,
    )
    _apply_local_budget(
        control_cfg,
        long_edge=anchor_local_resize_long_edge,
        max_kp=anchor_local_max_kp,
    )
    control_cfg["fusion"]["method"] = "equal_average"
    control_cfg["fusion"]["optimizer"] = "powell"
    control_cfg["clustering"]["method"] = "agglo"
    control_name = f"{experiment_prefix}-core4-single-control-{anchor_score_mode}-{anchor_calibration}-equalavg"
    control_out = f"{save_dir_root}/core4_fusion/{control_name}"
    variants.append(
        _make_variant(
            control_cfg,
            run_name=control_name,
            output_dir=control_out,
            notes={
                "phase": "core4_fusion",
                "variant": "single_control",
                "threshold_family": "single",
                "score_mode": anchor_score_mode,
                "calibration_method": anchor_calibration,
                "fusion_method": "equal_average",
                "wildlife_channels": CORE4_CHANNELS,
            },
        )
    )

    for fusion_method in fusion_methods:
        cfg = copy.deepcopy(base_cfg)
        _set_local_channels(cfg, CORE4_CHANNELS)
        _apply_route(
            cfg,
            score_mode=anchor_score_mode,
            calibration_method=anchor_calibration,
            threshold_family=anchor_threshold_family,
            multi_thresholds=multi_thresholds,
        )
        _apply_local_budget(
            cfg,
            long_edge=anchor_local_resize_long_edge,
            max_kp=anchor_local_max_kp,
        )
        cfg["fusion"]["method"] = fusion_method
        cfg["fusion"]["optimizer"] = "powell"
        cfg["clustering"]["method"] = "agglo"
        variant_name = f"{experiment_prefix}-core4-{anchor_threshold_family}-{anchor_score_mode}-{anchor_calibration}-{fusion_method}"
        variant_out = f"{save_dir_root}/core4_fusion/{variant_name}"
        variants.append(
            _make_variant(
                cfg,
                run_name=variant_name,
                output_dir=variant_out,
                notes={
                    "phase": "core4_fusion",
                    "variant": fusion_method,
                    "threshold_family": anchor_threshold_family,
                    "score_mode": anchor_score_mode,
                    "calibration_method": anchor_calibration,
                    "fusion_method": fusion_method,
                    "wildlife_channels": CORE4_CHANNELS,
                },
            )
        )
    return variants


def build_learned_fusion_variants(
    *,
    base_cfg: dict[str, Any],
    save_dir_root: str,
    experiment_prefix: str,
    multi_thresholds: list[float],
    learned_methods: list[str],
    anchor_score_mode: str,
    anchor_calibration: str,
    anchor_threshold_family: str,
    anchor_local_resize_long_edge: int,
    anchor_local_max_kp: int,
) -> list[dict[str, Any]]:
    variants: list[dict[str, Any]] = []

    control_cfg = copy.deepcopy(base_cfg)
    _set_local_channels(control_cfg, CORE4_CHANNELS)
    _apply_route(
        control_cfg,
        score_mode=anchor_score_mode,
        calibration_method=anchor_calibration,
        threshold_family=anchor_threshold_family,
        multi_thresholds=multi_thresholds,
    )
    _apply_local_budget(
        control_cfg,
        long_edge=anchor_local_resize_long_edge,
        max_kp=anchor_local_max_kp,
    )
    control_cfg["fusion"]["method"] = "linear"
    control_cfg["fusion"]["optimizer"] = "powell"
    control_cfg["clustering"]["method"] = "agglo"
    control_name = f"{experiment_prefix}-learned-linear-control-{anchor_threshold_family}-{anchor_score_mode}-{anchor_calibration}"
    control_out = f"{save_dir_root}/learned_fusion/{control_name}"
    variants.append(
        _make_variant(
            control_cfg,
            run_name=control_name,
            output_dir=control_out,
            notes={
                "phase": "learned_fusion",
                "variant": "linear_control",
                "threshold_family": anchor_threshold_family,
                "score_mode": anchor_score_mode,
                "calibration_method": anchor_calibration,
                "fusion_method": "linear",
                "wildlife_channels": CORE4_CHANNELS,
            },
        )
    )

    for method in learned_methods:
        cfg = copy.deepcopy(base_cfg)
        _set_local_channels(cfg, CORE4_CHANNELS)
        _apply_route(
            cfg,
            score_mode=anchor_score_mode,
            calibration_method=anchor_calibration,
            threshold_family=anchor_threshold_family,
            multi_thresholds=multi_thresholds,
        )
        _apply_local_budget(
            cfg,
            long_edge=anchor_local_resize_long_edge,
            max_kp=anchor_local_max_kp,
        )
        cfg["fusion"]["method"] = method
        cfg["clustering"]["method"] = "agglo"
        run_name = f"{experiment_prefix}-learned-{method}-{anchor_threshold_family}-{anchor_score_mode}-{anchor_calibration}"
        output_dir = f"{save_dir_root}/learned_fusion/{run_name}"
        variants.append(
            _make_variant(
                cfg,
                run_name=run_name,
                output_dir=output_dir,
                notes={
                    "phase": "learned_fusion",
                    "variant": method,
                    "threshold_family": anchor_threshold_family,
                    "score_mode": anchor_score_mode,
                    "calibration_method": anchor_calibration,
                    "fusion_method": method,
                    "wildlife_channels": CORE4_CHANNELS,
                },
            )
        )
    return variants


def main() -> None:
    args = parse_args()
    phase = _validate_phase(args.phase)
    route_channel = str(args.route_channel).strip()
    multi_thresholds = _parse_float_csv(args.multi_thresholds_csv)
    budget_variants = _parse_csv(args.budget_variants_csv)
    fusion_methods = _validate_fusion_method_list(_parse_csv(args.fusion_methods_csv))
    learned_methods = _validate_fusion_method_list(_parse_csv(args.learned_methods_csv))
    anchor_score_mode = _validate_score_mode(args.anchor_score_mode)
    anchor_calibration = _validate_calibration_method(args.anchor_calibration)
    anchor_threshold_family = _validate_threshold_family(args.anchor_threshold_family)

    experiment_dir = Path(args.experiment_dir).expanduser().resolve()
    base_cfg_path = experiment_dir / "configs" / "base-sal28-b050.yaml"
    base_cfg = _load_yaml(base_cfg_path)

    if phase == "route_surface":
        variants = build_route_surface_variants(
            base_cfg=base_cfg,
            save_dir_root=args.save_dir_root,
            experiment_prefix=args.experiment_prefix,
            route_channel=route_channel,
            multi_thresholds=multi_thresholds,
        )
    elif phase == "budget_surface":
        variants = build_budget_surface_variants(
            base_cfg=base_cfg,
            save_dir_root=args.save_dir_root,
            experiment_prefix=args.experiment_prefix,
            route_channel=route_channel,
            multi_thresholds=multi_thresholds,
            budget_variants=budget_variants,
            anchor_score_mode=anchor_score_mode,
            anchor_calibration=anchor_calibration,
            anchor_threshold_family=anchor_threshold_family,
        )
    elif phase == "core4_fusion":
        variants = build_core4_fusion_variants(
            base_cfg=base_cfg,
            save_dir_root=args.save_dir_root,
            experiment_prefix=args.experiment_prefix,
            multi_thresholds=multi_thresholds,
            fusion_methods=fusion_methods,
            anchor_score_mode=anchor_score_mode,
            anchor_calibration=anchor_calibration,
            anchor_threshold_family=anchor_threshold_family,
            anchor_local_resize_long_edge=int(args.anchor_local_resize_long_edge),
            anchor_local_max_kp=int(args.anchor_local_max_kp),
        )
    else:
        variants = build_learned_fusion_variants(
            base_cfg=base_cfg,
            save_dir_root=args.save_dir_root,
            experiment_prefix=args.experiment_prefix,
            multi_thresholds=multi_thresholds,
            learned_methods=learned_methods,
            anchor_score_mode=anchor_score_mode,
            anchor_calibration=anchor_calibration,
            anchor_threshold_family=anchor_threshold_family,
            anchor_local_resize_long_edge=int(args.anchor_local_resize_long_edge),
            anchor_local_max_kp=int(args.anchor_local_max_kp),
        )

    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_variants: list[dict[str, Any]] = []
    for variant in variants:
        run_name = str(variant["run_name"])
        config_path = out_dir / f"{run_name}.yaml"
        _write_yaml(config_path, variant["config"])
        manifest_variants.append(
            {
                "run_name": run_name,
                "config_path": str(config_path),
                "output_dir": str(variant["output_dir"]),
                "notes": variant["notes"],
            }
        )

    manifest = {
        "schema_version": 1,
        "phase": phase,
        "base_config_path": str(base_cfg_path),
        "route_channel": route_channel,
        "multi_thresholds": multi_thresholds,
        "budget_variants": budget_variants,
        "fusion_methods": fusion_methods,
        "learned_methods": learned_methods,
        "anchor": {
            "score_mode": anchor_score_mode,
            "calibration": anchor_calibration,
            "threshold_family": anchor_threshold_family,
            "local_resize_long_edge": int(args.anchor_local_resize_long_edge),
            "local_max_kp": int(args.anchor_local_max_kp),
        },
        "variants": manifest_variants,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
