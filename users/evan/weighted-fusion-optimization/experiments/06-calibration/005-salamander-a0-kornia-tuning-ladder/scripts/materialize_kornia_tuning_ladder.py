#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import yaml


PHASES = {"disk_lg_budget", "disk_lg_pair_volume", "disk_smnn_budget"}
DEFAULT_KORNIA_MAX_KP = [1024, 1536, 2048]
DEFAULT_LOCAL_RESIZE_LONG_EDGE = [320, 352, 384]
DEFAULT_SHORTLIST_B = [200, 250, 300]
DEFAULT_GATING_MODES = ["off", "on"]
SUPPORTED_CALIBRATION_METHODS = {"none", "platt", "isotonic"}
SUPPORTED_GATING_MODES = {"off", "on"}


def parse_args() -> argparse.Namespace:
    default_experiment_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Materialize Salamander Kornia tuning configs")
    parser.add_argument(
        "--experiment-dir",
        type=str,
        default=str(default_experiment_dir),
        help="Experiment root used to resolve the pinned base config.",
    )
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--phase", type=str, required=True, help=f"One of: {sorted(PHASES)}")
    parser.add_argument(
        "--kornia-max-kp-csv",
        type=str,
        default=",".join(str(x) for x in DEFAULT_KORNIA_MAX_KP),
        help="Comma-separated kornia_max_kp values for budget phases.",
    )
    parser.add_argument(
        "--local-resize-long-edge-csv",
        type=str,
        default=",".join(str(x) for x in DEFAULT_LOCAL_RESIZE_LONG_EDGE),
        help="Comma-separated local_resize_long_edge values for budget phases.",
    )
    parser.add_argument(
        "--shortlist-b-csv",
        type=str,
        default=",".join(str(x) for x in DEFAULT_SHORTLIST_B),
        help="Comma-separated retrieval.b values for the pair-volume phase.",
    )
    parser.add_argument(
        "--gating-modes-csv",
        type=str,
        default=",".join(DEFAULT_GATING_MODES),
        help="Comma-separated gating modes for the pair-volume phase: off,on.",
    )
    parser.add_argument(
        "--gating-low",
        type=float,
        default=0.15,
        help="Lower global-sim threshold when gating mode is on.",
    )
    parser.add_argument(
        "--gating-high",
        type=float,
        default=0.85,
        help="Upper global-sim threshold when gating mode is on.",
    )
    parser.add_argument(
        "--anchor-kornia-max-kp",
        type=int,
        default=2048,
        help="Kornia keypoint budget used for the pair-volume phase anchor.",
    )
    parser.add_argument(
        "--anchor-local-resize-long-edge",
        type=int,
        default=384,
        help="local_resize_long_edge used for the pair-volume phase anchor.",
    )
    parser.add_argument(
        "--calibration-method",
        type=str,
        default="platt",
        help="Calibration method for all generated configs.",
    )
    parser.add_argument(
        "--experiment-prefix",
        type=str,
        default="005-sal24",
        help="Prefix used to name generated experiment variants.",
    )
    parser.add_argument(
        "--save-dir-root",
        type=str,
        default="experiments/06-calibration/005-salamander-a0-kornia-tuning-ladder/artifacts/runs",
        help="logging.save_dir root recorded inside generated configs.",
    )
    return parser.parse_args()


def _parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in str(raw).split(",") if item.strip()]


def _parse_int_csv(raw: str) -> list[int]:
    values = [int(item) for item in _parse_csv(raw)]
    if not values:
        raise ValueError("Expected at least one integer value.")
    if len(values) != len(set(values)):
        raise ValueError("Duplicate integer values are not allowed.")
    return values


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


def _validate_phase(value: str) -> str:
    phase = str(value).strip().lower()
    if phase not in PHASES:
        raise ValueError(f"Unsupported phase {value!r}. Supported: {sorted(PHASES)}")
    return phase


def _validate_calibration_method(value: str) -> str:
    method = str(value).strip().lower()
    if method not in SUPPORTED_CALIBRATION_METHODS:
        raise ValueError(
            f"Unsupported calibration method {value!r}. Supported: {sorted(SUPPORTED_CALIBRATION_METHODS)}"
        )
    return method


def _validate_gating_modes(raw: str) -> list[str]:
    modes = [str(item).strip().lower() for item in _parse_csv(raw)]
    if not modes:
        raise ValueError("At least one gating mode is required.")
    unknown = sorted(set(modes) - SUPPORTED_GATING_MODES)
    if unknown:
        raise ValueError(f"Unsupported gating modes: {unknown}. Supported: {sorted(SUPPORTED_GATING_MODES)}")
    if len(modes) != len(set(modes)):
        raise ValueError("Duplicate gating modes are not allowed.")
    return modes


def _set_common_fields(
    cfg: dict[str, Any],
    *,
    run_name: str,
    output_dir: str,
    calibration_method: str,
) -> None:
    cfg.setdefault("experiment", {})
    cfg["experiment"]["name"] = run_name
    cfg.setdefault("logging", {})
    cfg["logging"]["save_dir"] = output_dir
    cfg.setdefault("calibration", {})
    cfg["calibration"]["method"] = calibration_method
    cfg.setdefault("fusion", {})
    cfg["fusion"]["uncalibrated_local_normalization"] = "none"
    cfg.setdefault("local", {})
    cfg["local"]["match_score_mode"] = "matches"
    cfg["local"]["wildlife_tools_channels"] = []
    cfg["local"]["enable_loftr"] = False
    cfg["local"]["skip_matching"] = False


def _materialize_budget_variants(
    base_cfg: dict[str, Any],
    *,
    phase: str,
    output_dir: Path,
    experiment_prefix: str,
    save_dir_root: str,
    calibration_method: str,
    channel_name: str,
    kornia_max_kp_values: list[int],
    local_resize_values: list[int],
) -> list[dict[str, Any]]:
    variants: list[dict[str, Any]] = []
    phase_slug = phase.replace("_", "-")
    for kp in kornia_max_kp_values:
        for resize in local_resize_values:
            variant_id = f"kp{kp}_r{resize}"
            run_name = f"{experiment_prefix}-{phase_slug}-kp{kp}-r{resize}-cal-{calibration_method}"
            config_path = output_dir / f"{run_name}.yaml"
            variant_output_dir = Path(save_dir_root) / phase / run_name
            cfg = copy.deepcopy(base_cfg)
            _set_common_fields(
                cfg,
                run_name=run_name,
                output_dir=str(variant_output_dir),
                calibration_method=calibration_method,
            )
            cfg["local"]["kornia_channels"] = [channel_name]
            cfg["local"]["kornia_max_kp"] = int(kp)
            cfg["local"]["local_resize_long_edge"] = int(resize)
            cfg["retrieval"]["b"] = 300
            cfg["local"]["gating"]["enabled"] = False
            _write_yaml(config_path, cfg)
            variants.append(
                {
                    "phase": phase,
                    "variant_id": variant_id,
                    "run_name": run_name,
                    "config_path": str(config_path),
                    "output_dir": str(variant_output_dir),
                    "channel_name": channel_name,
                    "kornia_max_kp": int(kp),
                    "local_resize_long_edge": int(resize),
                    "retrieval_b": 300,
                    "gating_mode": "off",
                    "calibration_method": calibration_method,
                }
            )
    return variants


def _materialize_pair_volume_variants(
    base_cfg: dict[str, Any],
    *,
    phase: str,
    output_dir: Path,
    experiment_prefix: str,
    save_dir_root: str,
    calibration_method: str,
    shortlist_b_values: list[int],
    gating_modes: list[str],
    gating_low: float,
    gating_high: float,
    anchor_kornia_max_kp: int,
    anchor_local_resize_long_edge: int,
) -> list[dict[str, Any]]:
    variants: list[dict[str, Any]] = []
    phase_slug = phase.replace("_", "-")
    for shortlist_b in shortlist_b_values:
        for gating_mode in gating_modes:
            gating_enabled = gating_mode == "on"
            variant_id = f"b{shortlist_b}_gating_{gating_mode}"
            run_name = (
                f"{experiment_prefix}-{phase_slug}-kp{anchor_kornia_max_kp}"
                f"-r{anchor_local_resize_long_edge}-b{shortlist_b}-gating-{gating_mode}-cal-{calibration_method}"
            )
            config_path = output_dir / f"{run_name}.yaml"
            variant_output_dir = Path(save_dir_root) / phase / run_name
            cfg = copy.deepcopy(base_cfg)
            _set_common_fields(
                cfg,
                run_name=run_name,
                output_dir=str(variant_output_dir),
                calibration_method=calibration_method,
            )
            cfg["local"]["kornia_channels"] = ["kornia_disk_lg"]
            cfg["local"]["kornia_max_kp"] = int(anchor_kornia_max_kp)
            cfg["local"]["local_resize_long_edge"] = int(anchor_local_resize_long_edge)
            cfg["retrieval"]["b"] = int(shortlist_b)
            cfg["local"]["gating"]["enabled"] = bool(gating_enabled)
            cfg["local"]["gating"]["low_threshold"] = float(gating_low)
            cfg["local"]["gating"]["high_threshold"] = float(gating_high)
            _write_yaml(config_path, cfg)
            variants.append(
                {
                    "phase": phase,
                    "variant_id": variant_id,
                    "run_name": run_name,
                    "config_path": str(config_path),
                    "output_dir": str(variant_output_dir),
                    "channel_name": "kornia_disk_lg",
                    "kornia_max_kp": int(anchor_kornia_max_kp),
                    "local_resize_long_edge": int(anchor_local_resize_long_edge),
                    "retrieval_b": int(shortlist_b),
                    "gating_mode": gating_mode,
                    "gating_enabled": bool(gating_enabled),
                    "calibration_method": calibration_method,
                }
            )
    return variants


def main() -> None:
    args = parse_args()
    experiment_dir = Path(args.experiment_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    phase = _validate_phase(args.phase)
    calibration_method = _validate_calibration_method(args.calibration_method)
    kornia_max_kp_values = _parse_int_csv(args.kornia_max_kp_csv)
    local_resize_values = _parse_int_csv(args.local_resize_long_edge_csv)
    shortlist_b_values = _parse_int_csv(args.shortlist_b_csv)
    gating_modes = _validate_gating_modes(args.gating_modes_csv)
    if args.gating_low > args.gating_high:
        raise ValueError(
            f"--gating-low must be <= --gating-high, got {args.gating_low} > {args.gating_high}"
        )

    base_cfg = _load_yaml(experiment_dir / "configs/base-k300-b300.yaml")
    output_dir.mkdir(parents=True, exist_ok=True)

    if phase == "disk_lg_budget":
        variants = _materialize_budget_variants(
            base_cfg,
            phase=phase,
            output_dir=output_dir,
            experiment_prefix=args.experiment_prefix,
            save_dir_root=args.save_dir_root,
            calibration_method=calibration_method,
            channel_name="kornia_disk_lg",
            kornia_max_kp_values=kornia_max_kp_values,
            local_resize_values=local_resize_values,
        )
    elif phase == "disk_smnn_budget":
        variants = _materialize_budget_variants(
            base_cfg,
            phase=phase,
            output_dir=output_dir,
            experiment_prefix=args.experiment_prefix,
            save_dir_root=args.save_dir_root,
            calibration_method=calibration_method,
            channel_name="kornia_disk_smnn",
            kornia_max_kp_values=kornia_max_kp_values,
            local_resize_values=local_resize_values,
        )
    else:
        variants = _materialize_pair_volume_variants(
            base_cfg,
            phase=phase,
            output_dir=output_dir,
            experiment_prefix=args.experiment_prefix,
            save_dir_root=args.save_dir_root,
            calibration_method=calibration_method,
            shortlist_b_values=shortlist_b_values,
            gating_modes=gating_modes,
            gating_low=float(args.gating_low),
            gating_high=float(args.gating_high),
            anchor_kornia_max_kp=int(args.anchor_kornia_max_kp),
            anchor_local_resize_long_edge=int(args.anchor_local_resize_long_edge),
        )

    manifest = {
        "schema_version": 1,
        "phase": phase,
        "experiment_dir": str(experiment_dir),
        "output_dir": str(output_dir),
        "experiment_prefix": args.experiment_prefix,
        "calibration_method": calibration_method,
        "variants": variants,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
