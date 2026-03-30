#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import yaml


FAST_CHANNELS = [
    "wt_superpoint_lg",
    "wt_aliked_lg",
    "wt_disk_lg",
    "wt_sift_lg",
    "kornia_keynet_adalam",
    "kornia_keynet_smnn",
    "kornia_disk_adalam",
    "kornia_disk_smnn",
]
SLOW_CHANNELS = ["wt_loftr"]
ALL_CHANNELS = [*FAST_CHANNELS, *SLOW_CHANNELS]
CHANNEL_STAGE = {name: "fast" for name in FAST_CHANNELS} | {name: "slow" for name in SLOW_CHANNELS}

SPECIES_SPECS = {
    "LynxID2025": {
        "slug": "lynxid2025",
        "base_config": "configs/base-lynx-miew.yaml",
    },
    "SalamanderID2025": {
        "slug": "salamanderid2025",
        "base_config": "configs/base-salamander-tta-vflip.yaml",
    },
    "SeaTurtleID2022": {
        "slug": "seaturtleid2022",
        "base_config": "configs/base-seaturtle-megadescriptor.yaml",
    },
}


def parse_args() -> argparse.Namespace:
    default_experiment_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Materialize MAT-01 single-channel pair-benchmark configs")
    parser.add_argument(
        "--experiment-dir",
        type=str,
        default=str(default_experiment_dir),
        help="Experiment root used to resolve pinned base configs.",
    )
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument(
        "--species-csv",
        type=str,
        default="LynxID2025,SalamanderID2025,SeaTurtleID2022",
        help="Comma-separated dataset names to materialize.",
    )
    parser.add_argument(
        "--stages-csv",
        type=str,
        default="fast",
        help="Comma-separated stage names from {fast,slow}.",
    )
    parser.add_argument(
        "--channel-names-csv",
        type=str,
        default="",
        help="Optional comma-separated explicit channel list. Must be compatible with --stages-csv.",
    )
    parser.add_argument(
        "--experiment-prefix",
        type=str,
        default="002-mat01",
        help="Prefix used to name generated experiment variants.",
    )
    parser.add_argument(
        "--save-dir-root",
        type=str,
        default="experiments/05-local-matching/002-cross-species-pair-benchmark-bakeoff/artifacts/runs",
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


def _validate_species(species_names: list[str]) -> list[str]:
    if not species_names:
        raise ValueError("No species selected for materialization.")
    unknown = sorted(set(species_names) - set(SPECIES_SPECS))
    if unknown:
        raise ValueError(f"Unsupported species names: {unknown}. Supported: {sorted(SPECIES_SPECS)}")
    return species_names


def _validate_stages(stage_names: list[str]) -> list[str]:
    if not stage_names:
        raise ValueError("No stages selected for materialization.")
    normalized = []
    for stage in stage_names:
        value = str(stage).strip().lower()
        if value not in {"fast", "slow"}:
            raise ValueError(f"Unsupported stage {stage!r}. Supported: ['fast', 'slow']")
        normalized.append(value)
    return normalized


def _select_channels(stage_names: list[str], requested_channels: list[str]) -> list[str]:
    if requested_channels:
        if len(requested_channels) != len(set(requested_channels)):
            raise ValueError("Duplicate channel names are not allowed.")
        unknown = sorted(set(requested_channels) - set(ALL_CHANNELS))
        if unknown:
            raise ValueError(f"Unsupported channel names: {unknown}. Supported: {ALL_CHANNELS}")
        incompatible = [name for name in requested_channels if CHANNEL_STAGE[name] not in set(stage_names)]
        if incompatible:
            raise ValueError(
                f"Requested channels are not compatible with stages {stage_names}: {incompatible}"
            )
        ordered = [name for name in ALL_CHANNELS if name in set(requested_channels)]
        return ordered

    return [name for name in ALL_CHANNELS if CHANNEL_STAGE[name] in set(stage_names)]


def _set_single_channel(cfg: dict[str, Any], channel_name: str) -> None:
    cfg.setdefault("local", {})
    cfg["local"]["skip_matching"] = False
    cfg["local"]["enable_loftr"] = channel_name == "wt_loftr"
    if channel_name.startswith("kornia_"):
        cfg["local"]["wildlife_tools_channels"] = []
        cfg["local"]["kornia_channels"] = [channel_name]
    else:
        cfg["local"]["wildlife_tools_channels"] = [channel_name]
        cfg["local"]["kornia_channels"] = []


def main() -> None:
    args = parse_args()
    experiment_dir = Path(args.experiment_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()

    species_names = _validate_species(_parse_csv(args.species_csv))
    stage_names = _validate_stages(_parse_csv(args.stages_csv))
    channel_names = _select_channels(stage_names, _parse_csv(args.channel_names_csv))
    if not channel_names:
        raise ValueError("No channels selected after applying stage/channel filters.")

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "experiment_dir": str(experiment_dir),
        "output_dir": str(output_dir),
        "species": species_names,
        "stages": stage_names,
        "channels": channel_names,
        "variants": [],
    }

    for species_name in species_names:
        spec = SPECIES_SPECS[species_name]
        base_config_path = (experiment_dir / spec["base_config"]).resolve()
        base = _load_yaml(base_config_path)
        species_slug = str(spec["slug"])

        for channel_name in channel_names:
            stage_name = CHANNEL_STAGE[channel_name]
            cfg = copy.deepcopy(base)
            cfg.setdefault("experiment", {})
            cfg["experiment"]["name"] = (
                f"{args.experiment_prefix}-{species_slug}-{stage_name}-{channel_name}"
            )
            cfg.setdefault("data", {})
            cfg["data"]["datasets"] = [species_name]
            _set_single_channel(cfg, channel_name)
            cfg.setdefault("logging", {})
            save_dir = f"{args.save_dir_root}/{species_slug}/{stage_name}/{channel_name}"
            cfg["logging"]["save_dir"] = save_dir

            config_path = output_dir / species_slug / stage_name / f"{channel_name}.yaml"
            _write_yaml(config_path, cfg)

            manifest["variants"].append(
                {
                    "species_name": species_name,
                    "species_slug": species_slug,
                    "stage": stage_name,
                    "channel_name": channel_name,
                    "channel_kind": "kornia" if channel_name.startswith("kornia_") else "wildlife_tools",
                    "base_config": str(base_config_path),
                    "config_path": str(config_path),
                    "output_dir": save_dir,
                }
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
