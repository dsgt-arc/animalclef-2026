#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import yaml


VARIANTS: dict[str, dict[str, Any]] = {
    "raw-control": {
        "preprocessing_mode": "none",
        "wildlife_tools_channels": [],
    },
    "crop-black-control": {
        "preprocessing_mode": "crop_black",
        "wildlife_tools_channels": [],
    },
    "raw-wt-disk-lg": {
        "preprocessing_mode": "none",
        "wildlife_tools_channels": ["wt_disk_lg"],
    },
    "raw-wt-aliked-lg": {
        "preprocessing_mode": "none",
        "wildlife_tools_channels": ["wt_aliked_lg"],
    },
    "raw-wt-superpoint-lg": {
        "preprocessing_mode": "none",
        "wildlife_tools_channels": ["wt_superpoint_lg"],
    },
    "crop-black-wt-disk-lg": {
        "preprocessing_mode": "crop_black",
        "wildlife_tools_channels": ["wt_disk_lg"],
    },
    "crop-black-wt-aliked-lg": {
        "preprocessing_mode": "crop_black",
        "wildlife_tools_channels": ["wt_aliked_lg"],
    },
    "crop-black-wt-superpoint-lg": {
        "preprocessing_mode": "crop_black",
        "wildlife_tools_channels": ["wt_superpoint_lg"],
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Materialize Lynx Phase A local-channel discovery configs")
    parser.add_argument("--base-config", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument(
        "--experiment-prefix",
        type=str,
        default="002-lynx-local",
        help="Prefix used to name the materialized experiment variants",
    )
    parser.add_argument(
        "--save-dir-root",
        type=str,
        default="experiments/05-local-matching/002-lynx-miew-cropblack-local-bakeoff/artifacts/discovery",
        help="Logging save_dir root recorded inside the materialized configs",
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


def main() -> None:
    args = parse_args()
    base_config_path = Path(args.base_config).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    base = _load_yaml(base_config_path)

    manifest: dict[str, Any] = {
        "base_config": str(base_config_path),
        "output_dir": str(output_dir),
        "variants": {},
    }

    for variant_name, spec in VARIANTS.items():
        cfg = copy.deepcopy(base)
        cfg.setdefault("experiment", {})
        cfg["experiment"]["name"] = f"{args.experiment_prefix}-{variant_name}"

        cfg.setdefault("preprocessing", {})
        dataset_modes = cfg["preprocessing"].setdefault("dataset_modes", {})
        dataset_modes["LynxID2025"] = spec["preprocessing_mode"]

        cfg.setdefault("local", {})
        channels = list(spec["wildlife_tools_channels"])
        cfg["local"]["skip_matching"] = len(channels) == 0
        cfg["local"]["wildlife_tools_channels"] = channels
        cfg["local"]["kornia_channels"] = []
        cfg["local"]["enable_loftr"] = False

        cfg.setdefault("logging", {})
        cfg["logging"]["save_dir"] = f"{args.save_dir_root}/{variant_name}"

        out_path = output_dir / f"{variant_name}.yaml"
        _write_yaml(out_path, cfg)
        manifest["variants"][variant_name] = {
            "config_path": str(out_path),
            "preprocessing_mode": spec["preprocessing_mode"],
            "wildlife_tools_channels": channels,
            "skip_matching": bool(cfg["local"]["skip_matching"]),
        }

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
