#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import yaml


DEFAULT_BACKENDS = ["agglo", "components"]
DEFAULT_LINEAR_OPTIMIZERS = ["powell", "random_dirichlet", "differential_evolution"]
DEFAULT_WILDLIFE_SUBSETS = ["core2", "core3_sift", "core3_superpoint", "core4", "core5_loftr"]
DEFAULT_KORNIA_VARIANTS = ["wildlife_anchor", "plus_kornia_disk_smnn", "plus_kornia_disk_lg"]
DEFAULT_MIXED_VARIANTS = [
    "wildlife_anchor",
    "plus_kornia_disk_smnn",
    "plus_kornia_disk_lg",
    "plus_top2_kornia",
]
DEFAULT_STRESS_VARIANTS = ["wildlife_anchor", "all_channels"]
DEFAULT_FUSION_METHODS = ["linear", "logistic"]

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
SUPPORTED_BACKENDS = {"agglo", "components", "hdbscan", "leiden"}
SUPPORTED_LINEAR_OPTIMIZERS = {"powell", "random_dirichlet", "differential_evolution"}
SUPPORTED_FUSION_METHODS = {"linear", "equal_average", "logistic", "xgboost"}
SUPPORTED_CALIBRATION_METHODS = {"none", "platt", "isotonic"}
PHASES = {
    "optimizer_backend",
    "wildlife_subset",
    "kornia_addon",
    "mixed_finalist",
    "all_channel_stress",
}

CHANNEL_SETS: dict[str, list[str]] = {
    "wildlife_anchor": ["wt_aliked_lg", "wt_disk_lg", "wt_sift_lg", "wt_superpoint_lg"],
    "core2": ["wt_aliked_lg", "wt_disk_lg"],
    "core3_sift": ["wt_aliked_lg", "wt_disk_lg", "wt_sift_lg"],
    "core3_superpoint": ["wt_aliked_lg", "wt_disk_lg", "wt_superpoint_lg"],
    "core4": ["wt_aliked_lg", "wt_disk_lg", "wt_sift_lg", "wt_superpoint_lg"],
    "core5_loftr": ["wt_aliked_lg", "wt_disk_lg", "wt_sift_lg", "wt_superpoint_lg", "wt_loftr"],
    "plus_kornia_disk_smnn": [
        "wt_aliked_lg",
        "wt_disk_lg",
        "wt_sift_lg",
        "wt_superpoint_lg",
        "kornia_disk_smnn",
    ],
    "plus_kornia_disk_lg": [
        "wt_aliked_lg",
        "wt_disk_lg",
        "wt_sift_lg",
        "wt_superpoint_lg",
        "kornia_disk_lg",
    ],
    "plus_top2_kornia": [
        "wt_aliked_lg",
        "wt_disk_lg",
        "wt_sift_lg",
        "wt_superpoint_lg",
        "kornia_disk_smnn",
        "kornia_disk_lg",
    ],
    "all_channels": [
        "wt_aliked_lg",
        "wt_disk_lg",
        "wt_sift_lg",
        "wt_superpoint_lg",
        "wt_loftr",
        "kornia_keynet_adalam",
        "kornia_keynet_smnn",
        "kornia_disk_adalam",
        "kornia_disk_smnn",
        "kornia_disk_lg",
    ],
}


def parse_args() -> argparse.Namespace:
    default_experiment_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Materialize Salamander fusion confirmation configs")
    parser.add_argument(
        "--experiment-dir",
        type=str,
        default=str(default_experiment_dir),
        help="Experiment root used to resolve the pinned base config.",
    )
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--phase", type=str, required=True, help=f"One of: {sorted(PHASES)}")
    parser.add_argument(
        "--backend-methods-csv",
        type=str,
        default=",".join(DEFAULT_BACKENDS),
        help="Comma-separated clustering backends for optimizer_backend.",
    )
    parser.add_argument(
        "--linear-optimizers-csv",
        type=str,
        default=",".join(DEFAULT_LINEAR_OPTIMIZERS),
        help="Comma-separated linear optimizers for optimizer_backend.",
    )
    parser.add_argument(
        "--wildlife-subsets-csv",
        type=str,
        default=",".join(DEFAULT_WILDLIFE_SUBSETS),
        help="Comma-separated wildlife subset ids for wildlife_subset.",
    )
    parser.add_argument(
        "--kornia-variants-csv",
        type=str,
        default=",".join(DEFAULT_KORNIA_VARIANTS),
        help="Comma-separated variant ids for kornia_addon.",
    )
    parser.add_argument(
        "--mixed-variants-csv",
        type=str,
        default=",".join(DEFAULT_MIXED_VARIANTS),
        help="Comma-separated variant ids for mixed_finalist.",
    )
    parser.add_argument(
        "--stress-variants-csv",
        type=str,
        default=",".join(DEFAULT_STRESS_VARIANTS),
        help="Comma-separated variant ids for all_channel_stress.",
    )
    parser.add_argument(
        "--fusion-methods-csv",
        type=str,
        default=",".join(DEFAULT_FUSION_METHODS),
        help="Comma-separated fusion methods for mixed_finalist or all_channel_stress.",
    )
    parser.add_argument(
        "--anchor-backend",
        type=str,
        default="agglo",
        help="Backend carried into later phases after optimizer_backend.",
    )
    parser.add_argument(
        "--anchor-linear-optimizer",
        type=str,
        default="powell",
        help="Linear optimizer carried into later phases after optimizer_backend.",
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
        default="004-sal23",
        help="Prefix used in generated run names.",
    )
    parser.add_argument(
        "--save-dir-root",
        type=str,
        default="experiments/07-fusion/004-salamander-a0-fusion-confirmation-matrix/artifacts/cross_val",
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


def _validate_phase(value: str) -> str:
    phase = str(value).strip().lower()
    if phase not in PHASES:
        raise ValueError(f"Unsupported phase {value!r}. Supported: {sorted(PHASES)}")
    return phase


def _validate_backend(value: str) -> str:
    backend = str(value).strip().lower()
    if backend not in SUPPORTED_BACKENDS:
        raise ValueError(f"Unsupported backend {value!r}. Supported: {sorted(SUPPORTED_BACKENDS)}")
    return backend


def _validate_backend_list(values: list[str]) -> list[str]:
    if not values:
        raise ValueError("At least one backend is required.")
    normalized = [_validate_backend(value) for value in values]
    if len(normalized) != len(set(normalized)):
        raise ValueError("Duplicate backend names are not allowed.")
    return normalized


def _validate_linear_optimizer(value: str) -> str:
    optimizer = str(value).strip().lower()
    if optimizer not in SUPPORTED_LINEAR_OPTIMIZERS:
        raise ValueError(
            f"Unsupported linear optimizer {value!r}. Supported: {sorted(SUPPORTED_LINEAR_OPTIMIZERS)}"
        )
    return optimizer


def _validate_linear_optimizer_list(values: list[str]) -> list[str]:
    if not values:
        raise ValueError("At least one linear optimizer is required.")
    normalized = [_validate_linear_optimizer(value) for value in values]
    if len(normalized) != len(set(normalized)):
        raise ValueError("Duplicate linear optimizers are not allowed.")
    return normalized


def _validate_calibration_method(value: str) -> str:
    method = str(value).strip().lower()
    if method not in SUPPORTED_CALIBRATION_METHODS:
        raise ValueError(
            f"Unsupported calibration method {value!r}. Supported: {sorted(SUPPORTED_CALIBRATION_METHODS)}"
        )
    return method


def _validate_fusion_methods(values: list[str]) -> list[str]:
    if not values:
        raise ValueError("At least one fusion method is required.")
    normalized = [str(value).strip().lower() for value in values]
    unknown = sorted(set(normalized) - SUPPORTED_FUSION_METHODS)
    if unknown:
        raise ValueError(f"Unsupported fusion methods: {unknown}. Supported: {sorted(SUPPORTED_FUSION_METHODS)}")
    if len(normalized) != len(set(normalized)):
        raise ValueError("Duplicate fusion methods are not allowed.")
    return normalized


def _validate_channel_set_ids(values: list[str], *, label: str) -> list[str]:
    if not values:
        raise ValueError(f"At least one {label} id is required.")
    normalized = [str(value).strip() for value in values if str(value).strip()]
    unknown = sorted(set(normalized) - set(CHANNEL_SETS))
    if unknown:
        raise ValueError(f"Unsupported {label} ids: {unknown}. Supported: {sorted(CHANNEL_SETS)}")
    if len(normalized) != len(set(normalized)):
        raise ValueError(f"Duplicate {label} ids are not allowed.")
    return normalized


def _set_channels(cfg: dict[str, Any], channel_names: list[str]) -> None:
    cfg.setdefault("local", {})
    cfg["local"]["skip_matching"] = False
    cfg["local"]["wildlife_tools_channels"] = [name for name in channel_names if name in WILDLIFE_CHANNELS]
    cfg["local"]["kornia_channels"] = [name for name in channel_names if name in KORNIA_CHANNELS]
    cfg["local"]["enable_loftr"] = "wt_loftr" in channel_names


def _run_name(
    *,
    prefix: str,
    phase: str,
    variant_id: str,
    calibration_method: str,
    clustering_method: str,
    fusion_method: str,
    fusion_optimizer: str | None,
) -> str:
    parts = [
        prefix,
        phase,
        variant_id.replace("_", "-"),
        f"cal-{calibration_method.replace('_', '-')}",
        f"backend-{clustering_method}",
    ]
    if fusion_method == "linear":
        if fusion_optimizer is None:
            raise ValueError("linear fusion requires a fusion optimizer")
        parts.extend(["linear", fusion_optimizer.replace("_", "-")])
    else:
        parts.append(f"fusion-{fusion_method.replace('_', '-')}")
    return "-".join(parts)


def _variant_records(
    *,
    phase: str,
    backends: list[str],
    linear_optimizers: list[str],
    wildlife_subset_ids: list[str],
    kornia_variant_ids: list[str],
    mixed_variant_ids: list[str],
    stress_variant_ids: list[str],
    fusion_methods: list[str],
    anchor_backend: str,
    anchor_linear_optimizer: str,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if phase == "optimizer_backend":
        for backend in backends:
            for optimizer in linear_optimizers:
                records.append(
                    {
                        "phase": phase,
                        "variant_id": "core4",
                        "channel_names": list(CHANNEL_SETS["core4"]),
                        "clustering_method": backend,
                        "fusion_method": "linear",
                        "fusion_optimizer": optimizer,
                    }
                )
        return records

    if phase == "wildlife_subset":
        for subset_id in wildlife_subset_ids:
            records.append(
                {
                    "phase": phase,
                    "variant_id": subset_id,
                    "channel_names": list(CHANNEL_SETS[subset_id]),
                    "clustering_method": anchor_backend,
                    "fusion_method": "linear",
                    "fusion_optimizer": anchor_linear_optimizer,
                }
            )
        return records

    if phase == "kornia_addon":
        for variant_id in kornia_variant_ids:
            records.append(
                {
                    "phase": phase,
                    "variant_id": variant_id,
                    "channel_names": list(CHANNEL_SETS[variant_id]),
                    "clustering_method": anchor_backend,
                    "fusion_method": "linear",
                    "fusion_optimizer": anchor_linear_optimizer,
                }
            )
        return records

    variant_ids = mixed_variant_ids if phase == "mixed_finalist" else stress_variant_ids
    for variant_id in variant_ids:
        for fusion_method in fusion_methods:
            fusion_optimizer = anchor_linear_optimizer if fusion_method == "linear" else None
            records.append(
                {
                    "phase": phase,
                    "variant_id": variant_id,
                    "channel_names": list(CHANNEL_SETS[variant_id]),
                    "clustering_method": anchor_backend,
                    "fusion_method": fusion_method,
                    "fusion_optimizer": fusion_optimizer,
                }
            )
    return records


def main() -> None:
    args = parse_args()
    experiment_dir = Path(args.experiment_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    phase = _validate_phase(args.phase)
    backends = _validate_backend_list(_parse_csv(args.backend_methods_csv))
    linear_optimizers = _validate_linear_optimizer_list(_parse_csv(args.linear_optimizers_csv))
    wildlife_subset_ids = _validate_channel_set_ids(_parse_csv(args.wildlife_subsets_csv), label="wildlife subset")
    kornia_variant_ids = _validate_channel_set_ids(_parse_csv(args.kornia_variants_csv), label="kornia variant")
    mixed_variant_ids = _validate_channel_set_ids(_parse_csv(args.mixed_variants_csv), label="mixed variant")
    stress_variant_ids = _validate_channel_set_ids(_parse_csv(args.stress_variants_csv), label="stress variant")
    fusion_methods = _validate_fusion_methods(_parse_csv(args.fusion_methods_csv))
    calibration_method = _validate_calibration_method(args.calibration_method)
    anchor_backend = _validate_backend(args.anchor_backend)
    anchor_linear_optimizer = _validate_linear_optimizer(args.anchor_linear_optimizer)

    variants = _variant_records(
        phase=phase,
        backends=backends,
        linear_optimizers=linear_optimizers,
        wildlife_subset_ids=wildlife_subset_ids,
        kornia_variant_ids=kornia_variant_ids,
        mixed_variant_ids=mixed_variant_ids,
        stress_variant_ids=stress_variant_ids,
        fusion_methods=fusion_methods,
        anchor_backend=anchor_backend,
        anchor_linear_optimizer=anchor_linear_optimizer,
    )

    base_config_path = (experiment_dir / "configs/base-sal21-core4.yaml").resolve()
    base = _load_yaml(base_config_path)

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "experiment_dir": str(experiment_dir),
        "output_dir": str(output_dir),
        "phase": phase,
        "anchor_backend": anchor_backend,
        "anchor_linear_optimizer": anchor_linear_optimizer,
        "calibration_method": calibration_method,
        "backends": backends,
        "linear_optimizers": linear_optimizers,
        "fusion_methods": fusion_methods,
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

        run_name = _run_name(
            prefix=args.experiment_prefix,
            phase=phase,
            variant_id=variant["variant_id"],
            calibration_method=calibration_method,
            clustering_method=variant["clustering_method"],
            fusion_method=variant["fusion_method"],
            fusion_optimizer=variant["fusion_optimizer"],
        )

        cfg["experiment"]["name"] = run_name
        cfg["data"]["datasets"] = ["SalamanderID2025"]
        cfg["calibration"]["method"] = calibration_method
        cfg["clustering"]["method"] = variant["clustering_method"]
        cfg["fusion"]["method"] = variant["fusion_method"]
        cfg["fusion"]["optimizer"] = variant["fusion_optimizer"]
        _set_channels(cfg, variant["channel_names"])

        save_dir = f"{args.save_dir_root}/{phase}/{run_name}"
        cfg["logging"]["save_dir"] = save_dir

        config_path = output_dir / phase / f"{run_name}.yaml"
        _write_yaml(config_path, cfg)

        manifest["variants"].append(
            {
                "phase": phase,
                "variant_id": variant["variant_id"],
                "channel_names": list(variant["channel_names"]),
                "clustering_method": variant["clustering_method"],
                "fusion_method": variant["fusion_method"],
                "fusion_optimizer": variant["fusion_optimizer"],
                "config_path": str(config_path),
                "output_dir": save_dir,
                "run_name": run_name,
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
