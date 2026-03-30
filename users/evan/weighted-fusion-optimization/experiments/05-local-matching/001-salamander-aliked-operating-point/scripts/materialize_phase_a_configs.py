#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import yaml


DEFAULT_LOCAL_RESIZE_LONG_EDGES = [320, 384, 448, 512]
DEFAULT_LOCAL_MAX_KPS = [768, 1024, 1536]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Materialize Phase A ALIKED operating-point configs")
    parser.add_argument("--base-config", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument(
        "--experiment-prefix",
        type=str,
        default="001-salamander-aliked-op",
        help="Prefix used to name the materialized experiment variants",
    )
    parser.add_argument(
        "--save-dir-root",
        type=str,
        default="experiments/05-local-matching/001-salamander-aliked-operating-point/artifacts/discovery",
        help="Logging save_dir root recorded inside the materialized configs",
    )
    parser.add_argument(
        "--local-resize-long-edges",
        type=int,
        nargs="+",
        default=DEFAULT_LOCAL_RESIZE_LONG_EDGES,
        help="Long-edge resize values to materialize.",
    )
    parser.add_argument(
        "--local-max-kps",
        type=int,
        nargs="+",
        default=DEFAULT_LOCAL_MAX_KPS,
        help="Keypoint budgets to materialize.",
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


def _variant_name(long_edge: int, max_kp: int) -> str:
    return f"le{long_edge}-kp{max_kp}"


def main() -> None:
    args = parse_args()
    base_config_path = Path(args.base_config).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    base = _load_yaml(base_config_path)

    manifest: dict[str, Any] = {
        "base_config": str(base_config_path),
        "output_dir": str(output_dir),
        "local_resize_long_edges": [int(x) for x in args.local_resize_long_edges],
        "local_max_kps": [int(x) for x in args.local_max_kps],
        "variants": {},
    }

    for long_edge in args.local_resize_long_edges:
        for max_kp in args.local_max_kps:
            variant_name = _variant_name(long_edge, max_kp)
            cfg = copy.deepcopy(base)
            cfg.setdefault("experiment", {})
            cfg["experiment"]["name"] = f"{args.experiment_prefix}-{variant_name}"
            cfg.setdefault("local", {})
            cfg["local"]["local_resize_long_edge"] = int(long_edge)
            cfg["local"]["local_max_kp"] = int(max_kp)
            cfg.setdefault("logging", {})
            cfg["logging"]["save_dir"] = f"{args.save_dir_root}/{variant_name}"

            out_path = output_dir / f"{variant_name}.yaml"
            _write_yaml(out_path, cfg)
            manifest["variants"][variant_name] = {
                "config_path": str(out_path),
                "local_resize_long_edge": int(long_edge),
                "local_max_kp": int(max_kp),
                "count_thresholds": list(cfg["local"].get("count_thresholds", [])),
            }

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
