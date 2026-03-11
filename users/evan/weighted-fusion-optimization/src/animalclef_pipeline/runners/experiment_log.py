from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any


@dataclass
class ExperimentRecord:
    timestamp_utc: str
    experiment_name: str
    output_dir: str
    submission_path: str
    config_path: str | None
    datasets: list[str]
    summary: dict[str, Any]

    @classmethod
    def from_run(
        cls,
        *,
        experiment_name: str,
        output_dir: str,
        submission_path: str,
        config_path: str | None,
        datasets: list[str],
        summary: dict[str, Any],
    ) -> "ExperimentRecord":
        return cls(
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            experiment_name=str(experiment_name),
            output_dir=str(output_dir),
            submission_path=str(submission_path),
            config_path=str(config_path) if config_path else None,
            datasets=[str(d) for d in datasets],
            summary=summary,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def append_experiment_record(path: str | Path, record: ExperimentRecord) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record.to_dict(), sort_keys=True))
        f.write("\n")
    return p


def load_experiment_records(path: str | Path) -> list[ExperimentRecord]:
    p = Path(path)
    if not p.exists():
        return []
    out: list[ExperimentRecord] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            out.append(ExperimentRecord(**data))
    return out


def next_experiment_id(experiments_dir: str | Path) -> int:
    p = Path(experiments_dir)
    if not p.exists():
        return 0
    max_id = -1
    for child in p.iterdir():
        if not child.is_dir():
            continue
        prefix = child.name.split("-", 1)[0]
        if prefix.isdigit():
            max_id = max(max_id, int(prefix))
    return max_id + 1


def diff_configs(cfg_a: dict[str, Any], cfg_b: dict[str, Any]) -> dict[str, tuple[Any, Any]]:
    def _flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in d.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, dict):
                out.update(_flatten(v, key))
            else:
                out[key] = v
        return out

    a_flat = _flatten(cfg_a)
    b_flat = _flatten(cfg_b)
    keys = sorted(set(a_flat) | set(b_flat))
    diffs: dict[str, tuple[Any, Any]] = {}
    for key in keys:
        a_val = a_flat.get(key)
        b_val = b_flat.get(key)
        if a_val != b_val:
            diffs[key] = (a_val, b_val)
    return diffs


__all__ = [
    "ExperimentRecord",
    "append_experiment_record",
    "load_experiment_records",
    "next_experiment_id",
    "diff_configs",
]
