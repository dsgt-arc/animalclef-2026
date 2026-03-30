#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import yaml


DEFAULT_PAIRBENCH_CHANNELS = [
    "wt_sift_lg",
    "wt_disk_lg",
    "wt_aliked_lg",
    "wt_loftr",
    "wt_superpoint_lg",
]
DEFAULT_WT_ARI_CHANNELS = [
    "wt_sift_lg",
    "wt_disk_lg",
    "wt_aliked_lg",
    "wt_loftr",
    "wt_superpoint_lg",
]
DEFAULT_KORNIA_ARI_CHANNELS = [
    "kornia_keynet_adalam",
    "kornia_keynet_smnn",
    "kornia_disk_adalam",
    "kornia_disk_smnn",
    "kornia_disk_lg",
]
DEFAULT_WINNING_BUDGET_BRANCH = "k300_b300"
SUPPORTED_CHANNELS = {
    *DEFAULT_PAIRBENCH_CHANNELS,
    *DEFAULT_KORNIA_ARI_CHANNELS,
}
WILDLIFE_CHANNELS = {
    "wt_superpoint_lg",
    "wt_aliked_lg",
    "wt_disk_lg",
    "wt_sift_lg",
    "wt_loftr",
}
KORNIA_CHANNELS = {
    "kornia_keynet_adalam",
    "kornia_keynet_smnn",
    "kornia_disk_adalam",
    "kornia_disk_smnn",
    "kornia_disk_lg",
}
BUDGET_BRANCHES = {
    "k050_b050": {
        "slug": "k050_b050",
        "base_config": "configs/base-a0-k050-b050.yaml",
    },
    "k300_b300": {
        "slug": "k300_b300",
        "base_config": "configs/base-a0-k300-b300.yaml",
    },
}
BUDGET_BRANCH_ALIASES = {
    "selected": DEFAULT_WINNING_BUDGET_BRANCH,
    "winning": DEFAULT_WINNING_BUDGET_BRANCH,
}
PHASES = {"pairbench", "ari_wt", "ari_kornia", "finalist_fusion"}


def parse_args() -> argparse.Namespace:
    default_experiment_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Materialize Salamander A0 WildFusion ladder configs")
    parser.add_argument(
        "--experiment-dir",
        type=str,
        default=str(default_experiment_dir),
        help="Experiment root used to resolve pinned base configs.",
    )
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument(
        "--budget-branch",
        type=str,
        default="selected",
        help=(
            "Budget branch to use. Defaults to the SAL-16 winner "
            f"'selected' -> {DEFAULT_WINNING_BUDGET_BRANCH}. "
            "Explicit options: k050_b050, k300_b300."
        ),
    )
    parser.add_argument(
        "--phase",
        type=str,
        required=True,
        help="One of: pairbench, ari_wt, ari_kornia, finalist_fusion",
    )
    parser.add_argument(
        "--channel-names-csv",
        type=str,
        default="",
        help="Optional comma-separated explicit channel list.",
    )
    parser.add_argument(
        "--calibration-methods-csv",
        type=str,
        default="none,platt,isotonic",
        help="Comma-separated calibration methods for ARI/fusion phases.",
    )
    parser.add_argument(
        "--fusion-methods-csv",
        type=str,
        default="equal_average,powell_linear",
        help="Comma-separated fusion methods for finalist_fusion.",
    )
    parser.add_argument(
        "--experiment-prefix",
        type=str,
        default="004-sal17",
        help="Prefix used to name generated experiment variants.",
    )
    parser.add_argument(
        "--match-score-mode",
        type=str,
        default="",
        help="Optional override for local.match_score_mode. Supported: matches, match_ratio.",
    )
    parser.add_argument(
        "--uncalibrated-local-normalization",
        type=str,
        default="",
        help="Optional override for fusion.uncalibrated_local_normalization. Supported: none, minmax, rank.",
    )
    parser.add_argument(
        "--save-dir-root",
        type=str,
        default="experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/artifacts/runs",
        help="logging.save_dir root recorded inside generated configs.",
    )
    return parser.parse_args()


def _parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in str(raw).split(",") if item.strip()]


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


def _validate_budget_branch(value: str) -> str:
    key = str(value).strip().lower()
    key = BUDGET_BRANCH_ALIASES.get(key, key)
    if key not in BUDGET_BRANCHES:
        supported = sorted(BUDGET_BRANCHES)
        aliases = sorted(BUDGET_BRANCH_ALIASES)
        raise ValueError(
            f"Unsupported budget branch {value!r}. Supported explicit branches: {supported}; aliases: {aliases}"
        )
    return key


def _validate_phase(value: str) -> str:
    key = str(value).strip().lower()
    if key not in PHASES:
        raise ValueError(f"Unsupported phase {value!r}. Supported: {sorted(PHASES)}")
    return key


def _validate_channels(phase: str, requested: list[str]) -> list[str]:
    if requested:
        if len(requested) != len(set(requested)):
            raise ValueError("Duplicate channel names are not allowed.")
        unknown = sorted(set(requested) - SUPPORTED_CHANNELS)
        if unknown:
            raise ValueError(f"Unsupported channel names: {unknown}. Supported: {sorted(SUPPORTED_CHANNELS)}")
        if phase == "ari_wt":
            invalid = sorted(set(requested) - WILDLIFE_CHANNELS)
            if invalid:
                raise ValueError(f"ari_wt only accepts wildlife-tools channels, got {invalid}")
        if phase == "ari_kornia":
            invalid = sorted(set(requested) - KORNIA_CHANNELS)
            if invalid:
                raise ValueError(f"ari_kornia only accepts Kornia channels, got {invalid}")
        return requested

    if phase == "pairbench":
        return list(DEFAULT_PAIRBENCH_CHANNELS)
    if phase == "ari_wt":
        return list(DEFAULT_WT_ARI_CHANNELS)
    if phase == "ari_kornia":
        return list(DEFAULT_KORNIA_ARI_CHANNELS)
    return []


def _validate_calibration_methods(phase: str, methods: list[str]) -> list[str]:
    if phase == "pairbench":
        return ["none"]
    if not methods:
        raise ValueError(f"{phase} requires at least one calibration method")
    supported = {"none", "platt", "isotonic"}
    unknown = sorted(set(methods) - supported)
    if unknown:
        raise ValueError(f"Unsupported calibration methods: {unknown}. Supported: {sorted(supported)}")
    return methods


def _validate_fusion_methods(phase: str, methods: list[str]) -> list[str]:
    if phase != "finalist_fusion":
        return ["equal_average"]
    if not methods:
        raise ValueError("finalist_fusion requires at least one fusion method")
    supported = {"equal_average", "powell_linear"}
    unknown = sorted(set(methods) - supported)
    if unknown:
        raise ValueError(f"Unsupported fusion methods: {unknown}. Supported: {sorted(supported)}")
    return methods


def _validate_match_score_mode(value: str) -> str | None:
    key = str(value).strip().lower()
    if not key:
        return None
    supported = {"matches", "match_ratio"}
    if key not in supported:
        raise ValueError(f"Unsupported match score mode {value!r}. Supported: {sorted(supported)}")
    return key


def _validate_uncalibrated_local_normalization(value: str) -> str | None:
    key = str(value).strip().lower()
    if not key:
        return None
    supported = {"none", "minmax", "rank"}
    if key not in supported:
        raise ValueError(
            f"Unsupported uncalibrated local normalization {value!r}. Supported: {sorted(supported)}"
        )
    return key


def _slugify_channel_names(channel_names: list[str]) -> str:
    return "--".join(name.replace("_", "-") for name in channel_names)


def _set_channels(cfg: dict[str, Any], channel_names: list[str]) -> None:
    cfg.setdefault("local", {})
    cfg["local"]["skip_matching"] = False
    cfg["local"]["wildlife_tools_channels"] = [name for name in channel_names if name in WILDLIFE_CHANNELS]
    cfg["local"]["kornia_channels"] = [name for name in channel_names if name in KORNIA_CHANNELS]
    cfg["local"]["enable_loftr"] = "wt_loftr" in channel_names


def _base_variant_records(
    *,
    phase: str,
    channel_names: list[str],
    calibration_methods: list[str],
    fusion_methods: list[str],
) -> list[dict[str, Any]]:
    if phase == "pairbench":
        return [
            {
                "phase": phase,
                "channel_names": [channel_name],
                "calibration_method": "none",
                "fusion_method": "equal_average",
            }
            for channel_name in channel_names
        ]
    if phase in {"ari_wt", "ari_kornia"}:
        records = []
        for channel_name in channel_names:
            for calibration_method in calibration_methods:
                records.append(
                    {
                        "phase": phase,
                        "channel_names": [channel_name],
                        "calibration_method": calibration_method,
                        "fusion_method": "equal_average",
                    }
                )
        return records
    if len(channel_names) < 2:
        raise ValueError("finalist_fusion requires at least two channels in --channel-names-csv")
    records = []
    for calibration_method in calibration_methods:
        for fusion_method in fusion_methods:
            records.append(
                {
                    "phase": phase,
                    "channel_names": list(channel_names),
                    "calibration_method": calibration_method,
                    "fusion_method": fusion_method,
                }
            )
    return records


def main() -> None:
    args = parse_args()
    experiment_dir = Path(args.experiment_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    budget_branch = _validate_budget_branch(args.budget_branch)
    phase = _validate_phase(args.phase)

    requested_channels = _parse_csv(args.channel_names_csv)
    channel_names = _validate_channels(phase, requested_channels)
    calibration_methods = _validate_calibration_methods(phase, _parse_csv(args.calibration_methods_csv))
    fusion_methods = _validate_fusion_methods(phase, _parse_csv(args.fusion_methods_csv))
    match_score_mode = _validate_match_score_mode(args.match_score_mode)
    uncalibrated_local_normalization = _validate_uncalibrated_local_normalization(
        args.uncalibrated_local_normalization
    )
    variants = _base_variant_records(
        phase=phase,
        channel_names=channel_names,
        calibration_methods=calibration_methods,
        fusion_methods=fusion_methods,
    )

    branch_spec = BUDGET_BRANCHES[budget_branch]
    base_config_path = (experiment_dir / branch_spec["base_config"]).resolve()
    base = _load_yaml(base_config_path)

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "experiment_dir": str(experiment_dir),
        "output_dir": str(output_dir),
        "budget_branch_requested": args.budget_branch,
        "budget_branch": budget_branch,
        "phase": phase,
        "channel_names_requested": requested_channels,
        "calibration_methods": calibration_methods,
        "fusion_methods": fusion_methods,
        "match_score_mode": match_score_mode,
        "uncalibrated_local_normalization": uncalibrated_local_normalization,
        "variants": [],
    }

    for variant in variants:
        cfg = copy.deepcopy(base)
        cfg.setdefault("experiment", {})
        cfg.setdefault("data", {})
        cfg.setdefault("logging", {})
        cfg.setdefault("calibration", {})
        cfg.setdefault("fusion", {})
        cfg.setdefault("clustering", {})

        channel_slug = _slugify_channel_names(variant["channel_names"])
        cal_slug = str(variant["calibration_method"]).replace("_", "-")
        fusion_slug = str(variant["fusion_method"]).replace("_", "-")

        name_parts = [args.experiment_prefix, budget_branch, phase, channel_slug]
        if phase != "pairbench":
            name_parts.append(f"cal-{cal_slug}")
        if phase == "finalist_fusion":
            name_parts.append(f"fusion-{fusion_slug}")
        run_name = "-".join(name_parts)

        cfg["experiment"]["name"] = run_name
        cfg["data"]["datasets"] = ["SalamanderID2025"]
        _set_channels(cfg, variant["channel_names"])
        cfg["calibration"]["method"] = variant["calibration_method"]
        cfg["fusion"]["method"] = variant["fusion_method"]
        if match_score_mode is not None:
            cfg["local"]["match_score_mode"] = match_score_mode
        if uncalibrated_local_normalization is not None:
            cfg["fusion"]["uncalibrated_local_normalization"] = uncalibrated_local_normalization

        if phase == "finalist_fusion":
            cfg["clustering"]["method"] = "agglo"

        save_dir = f"{args.save_dir_root}/{budget_branch}/{phase}/{run_name}"
        cfg["logging"]["save_dir"] = save_dir

        config_path = output_dir / budget_branch / phase / f"{run_name}.yaml"
        _write_yaml(config_path, cfg)

        manifest["variants"].append(
            {
                "budget_branch": budget_branch,
                "phase": phase,
                "channel_names": list(variant["channel_names"]),
                "config_path": str(config_path),
                "output_dir": save_dir,
                "calibration_method": variant["calibration_method"],
                "fusion_method": variant["fusion_method"],
                "match_score_mode": cfg["local"]["match_score_mode"],
                "uncalibrated_local_normalization": cfg["fusion"]["uncalibrated_local_normalization"],
                "run_name": run_name,
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
