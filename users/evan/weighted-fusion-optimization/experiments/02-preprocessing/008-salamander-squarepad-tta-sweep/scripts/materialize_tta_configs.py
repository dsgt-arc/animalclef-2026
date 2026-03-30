#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import yaml


VARIANTS = {
    "tta-off": {"tta_hflip": False, "tta_vflip": False},
    "tta-hflip": {"tta_hflip": True, "tta_vflip": False},
    "tta-vflip": {"tta_hflip": False, "tta_vflip": True},
    "tta-hflip-vflip": {"tta_hflip": True, "tta_vflip": True},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Materialize TTA config variants from a base YAML")
    parser.add_argument("--base-config", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument(
        "--experiment-prefix",
        type=str,
        default="008-salamander-squarepad",
        help="Prefix used to name the materialized experiment variants",
    )
    parser.add_argument(
        "--save-dir-root",
        type=str,
        default="experiments/02-preprocessing/008-salamander-squarepad-tta-sweep/artifacts",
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

    manifest = {
        "base_config": str(base_config_path),
        "output_dir": str(output_dir),
        "variants": {},
    }

    for variant_name, flags in VARIANTS.items():
        cfg = copy.deepcopy(base)
        cfg.setdefault("experiment", {})
        cfg["experiment"]["name"] = f"{args.experiment_prefix}-{variant_name}"
        cfg.setdefault("global", {})
        cfg["global"]["tta_hflip"] = flags["tta_hflip"]
        cfg["global"]["tta_vflip"] = flags["tta_vflip"]
        cfg.setdefault("logging", {})
        cfg["logging"]["save_dir"] = f"{args.save_dir_root}/{variant_name}"

        out_path = output_dir / f"{variant_name}.yaml"
        _write_yaml(out_path, cfg)
        manifest["variants"][variant_name] = {
            "config_path": str(out_path),
            "tta_hflip": flags["tta_hflip"],
            "tta_vflip": flags["tta_vflip"],
        }

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
