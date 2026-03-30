#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import yaml


GEOMETRY_BASE = {
    "enabled": True,
    "datasets": ["SalamanderID2025"],
    "sam3_model_id": "facebook/sam3",
    "body_prompt": "salamander",
    "spot_prompt": "yellow spots",
    "body_instance_threshold": 0.4,
    "body_mask_threshold": 0.4,
    "spot_instance_threshold": 0.2,
    "spot_mask_threshold": 0.2,
    "body_open_kernel": 5,
    "body_close_kernel": 7,
    "body_blur_sigma": 3.0,
    "spot_open_kernel": 3,
    "spot_close_kernel": 5,
    "spot_blur_sigma": 0.0,
    "spot_min_area_ratio": 0.0002,
    "spot_max_area_ratio": 0.05,
    "spot_max_count": 80,
    "geom_pair_dim": 128,
    "geom_edge_dim": 96,
    "cache_enabled": True,
    "cache_subdir": "spot_cache",
    "local_mask_mode": "spot",
    "run_spot_geometry": True,
    "geometry_channels": ["spot_constellation", "spot_delaunay"],
    "run_spot_masked_wildlife": False,
    "run_spot_masked_kornia": False,
}


VARIANTS = {
    "raw-only": {
        "description": "Control: current best-known raw ALIKED + vflip stack, no spot geometry.",
        "wildlife_tools_channels": ["wt_aliked_lg"],
        "salamander_spot": {
            "enabled": False,
            "run_spot_geometry": False,
            "geometry_channels": ["spot_constellation", "spot_delaunay"],
            "run_spot_masked_wildlife": False,
            "run_spot_masked_kornia": False,
        },
    },
    "raw-plus-constellation": {
        "description": "Add only the spot_constellation geometry channel on top of raw ALIKED.",
        "wildlife_tools_channels": ["wt_aliked_lg"],
        "salamander_spot": {
            **GEOMETRY_BASE,
            "geometry_channels": ["spot_constellation"],
        },
    },
    "raw-plus-delaunay": {
        "description": "Add only the spot_delaunay geometry channel on top of raw ALIKED.",
        "wildlife_tools_channels": ["wt_aliked_lg"],
        "salamander_spot": {
            **GEOMETRY_BASE,
            "geometry_channels": ["spot_delaunay"],
        },
    },
    "raw-plus-both-geometry": {
        "description": "Add both spot geometry channels on top of raw ALIKED.",
        "wildlife_tools_channels": ["wt_aliked_lg"],
        "salamander_spot": copy.deepcopy(GEOMETRY_BASE),
    },
    "geometry-only": {
        "description": "Remove raw ALIKED and test only the two spot geometry channels.",
        "wildlife_tools_channels": [],
        "salamander_spot": copy.deepcopy(GEOMETRY_BASE),
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Materialize Salamander raw-plus-spot-geometry variants from a base YAML"
    )
    parser.add_argument("--base-config", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument(
        "--experiment-prefix",
        type=str,
        default="002-salamander-spot-geometry",
        help="Prefix used to name the materialized experiment variants",
    )
    parser.add_argument(
        "--save-dir-root",
        type=str,
        default=(
            "experiments/10-species-specialized/"
            "002-salamander-raw-plus-spot-geometry/artifacts/discovery"
        ),
        help="logging.save_dir root recorded inside the materialized configs",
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

    for variant_name, variant_spec in VARIANTS.items():
        cfg = copy.deepcopy(base)
        cfg.setdefault("experiment", {})
        cfg["experiment"]["name"] = f"{args.experiment_prefix}-{variant_name}"

        cfg.setdefault("local", {})
        cfg["local"]["wildlife_tools_channels"] = list(variant_spec["wildlife_tools_channels"])
        cfg["local"]["kornia_channels"] = []
        cfg["local"]["enable_loftr"] = False
        cfg["local"]["skip_matching"] = False
        cfg["local"]["salamander_spot"] = copy.deepcopy(variant_spec["salamander_spot"])

        cfg.setdefault("logging", {})
        cfg["logging"]["save_dir"] = f"{args.save_dir_root}/{variant_name}"

        out_path = output_dir / f"{variant_name}.yaml"
        _write_yaml(out_path, cfg)
        manifest["variants"][variant_name] = {
            "config_path": str(out_path),
            "description": str(variant_spec["description"]),
            "wildlife_tools_channels": list(variant_spec["wildlife_tools_channels"]),
            "salamander_spot": copy.deepcopy(variant_spec["salamander_spot"]),
        }

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
