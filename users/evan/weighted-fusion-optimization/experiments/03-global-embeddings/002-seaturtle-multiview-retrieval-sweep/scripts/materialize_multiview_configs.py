#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import yaml


VARIANTS: list[dict[str, Any]] = [
    {
        "name": "control",
        "description": "Current reviewed raw single-view control.",
        "multiview_modes": [],
        "multiview_pool": "average",
    },
    {
        "name": "crop-black-only",
        "description": "Single-view crop_black challenger to isolate background suppression alone.",
        "multiview_modes": ["crop_black"],
        "multiview_pool": "average",
    },
    {
        "name": "raw-plus-crop-black-avg",
        "description": "Dataset default plus crop_black, averaged.",
        "multiview_modes": ["dataset_default", "crop_black"],
        "multiview_pool": "average",
    },
    {
        "name": "raw-plus-crop-black-max",
        "description": "Dataset default plus crop_black, max pooled.",
        "multiview_modes": ["dataset_default", "crop_black"],
        "multiview_pool": "max",
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Materialize SeaTurtle multiview retrieval configs")
    parser.add_argument("--base-config", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument(
        "--experiment-prefix",
        type=str,
        default="002-seaturtle-multiview",
        help="Prefix used to name the materialized experiment variants",
    )
    parser.add_argument(
        "--save-dir-root",
        type=str,
        default="experiments/03-global-embeddings/002-seaturtle-multiview-retrieval-sweep/artifacts/discovery",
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

    for variant in VARIANTS:
        name = str(variant["name"])
        cfg = copy.deepcopy(base)
        cfg.setdefault("experiment", {})
        cfg["experiment"]["name"] = f"{args.experiment_prefix}-{name}"
        cfg.setdefault("preprocessing", {})
        cfg["preprocessing"]["multiview_modes"] = list(variant["multiview_modes"])
        cfg["preprocessing"]["multiview_pool"] = str(variant["multiview_pool"])
        cfg.setdefault("logging", {})
        cfg["logging"]["save_dir"] = f"{args.save_dir_root}/{name}"

        out_path = output_dir / f"{name}.yaml"
        _write_yaml(out_path, cfg)
        manifest["variants"][name] = {
            "config_path": str(out_path),
            "description": str(variant["description"]),
            "multiview_modes": list(variant["multiview_modes"]),
            "multiview_pool": str(variant["multiview_pool"]),
        }

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
