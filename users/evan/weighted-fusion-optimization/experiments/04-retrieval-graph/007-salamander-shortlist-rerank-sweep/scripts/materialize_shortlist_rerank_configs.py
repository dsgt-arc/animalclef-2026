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
        "name": "control-k050-b050-mutual-on-raw",
        "description": "Current reviewed control on the 008 tta-vflip stack.",
        "k": 50,
        "b": 50,
        "mutual_knn": True,
        "rerank": {"method": "none", "k1": 20, "k2": 6, "lambda_value": 0.3},
    },
    {
        "name": "k050-b050-mutual-off-raw",
        "description": "Same control with asymmetric pair generation.",
        "k": 50,
        "b": 50,
        "mutual_knn": False,
        "rerank": {"method": "none", "k1": 20, "k2": 6, "lambda_value": 0.3},
    },
    {
        "name": "k050-b030-mutual-on-raw",
        "description": "Same retrieval graph as control, but smaller local shortlist.",
        "k": 50,
        "b": 30,
        "mutual_knn": True,
        "rerank": {"method": "none", "k1": 20, "k2": 6, "lambda_value": 0.3},
    },
    {
        "name": "k075-b050-mutual-on-raw",
        "description": "Moderately deeper retrieval graph with the same local shortlist.",
        "k": 75,
        "b": 50,
        "mutual_knn": True,
        "rerank": {"method": "none", "k1": 20, "k2": 6, "lambda_value": 0.3},
    },
    {
        "name": "k100-b050-mutual-on-raw",
        "description": "Deeper retrieval graph while keeping local cost fixed.",
        "k": 100,
        "b": 50,
        "mutual_knn": True,
        "rerank": {"method": "none", "k1": 20, "k2": 6, "lambda_value": 0.3},
    },
    {
        "name": "k100-b075-mutual-on-raw",
        "description": "Deeper retrieval graph and larger local shortlist.",
        "k": 100,
        "b": 75,
        "mutual_knn": True,
        "rerank": {"method": "none", "k1": 20, "k2": 6, "lambda_value": 0.3},
    },
    {
        "name": "k050-b050-mutual-on-rr-k20-k6-l03",
        "description": "k-reciprocal rerank on the exact current control.",
        "k": 50,
        "b": 50,
        "mutual_knn": True,
        "rerank": {"method": "k_reciprocal_jaccard", "k1": 20, "k2": 6, "lambda_value": 0.3},
    },
    {
        "name": "k075-b050-mutual-on-rr-k20-k6-l03",
        "description": "k-reciprocal rerank on a moderately deeper graph.",
        "k": 75,
        "b": 50,
        "mutual_knn": True,
        "rerank": {"method": "k_reciprocal_jaccard", "k1": 20, "k2": 6, "lambda_value": 0.3},
    },
    {
        "name": "k075-b050-mutual-on-rr-k30-k6-l03",
        "description": "Higher-k1 rerank sensitivity check on the moderately deeper graph.",
        "k": 75,
        "b": 50,
        "mutual_knn": True,
        "rerank": {"method": "k_reciprocal_jaccard", "k1": 30, "k2": 6, "lambda_value": 0.3},
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Materialize Salamander shortlist/rerank sweep configs")
    parser.add_argument("--base-config", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument(
        "--experiment-prefix",
        type=str,
        default="007-salamander-shortlist-rerank",
        help="Prefix used to name the materialized experiment variants",
    )
    parser.add_argument(
        "--save-dir-root",
        type=str,
        default="experiments/04-retrieval-graph/007-salamander-shortlist-rerank-sweep/artifacts/discovery",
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
        cfg.setdefault("retrieval", {})
        cfg["retrieval"]["k"] = int(variant["k"])
        cfg["retrieval"]["b"] = int(variant["b"])
        cfg["retrieval"]["mutual_knn"] = bool(variant["mutual_knn"])
        cfg["retrieval"]["rerank"] = copy.deepcopy(variant["rerank"])
        cfg.setdefault("logging", {})
        cfg["logging"]["save_dir"] = f"{args.save_dir_root}/{name}"

        out_path = output_dir / f"{name}.yaml"
        _write_yaml(out_path, cfg)
        manifest["variants"][name] = {
            "config_path": str(out_path),
            "description": str(variant["description"]),
            "k": int(variant["k"]),
            "b": int(variant["b"]),
            "mutual_knn": bool(variant["mutual_knn"]),
            "rerank": copy.deepcopy(variant["rerank"]),
        }

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
