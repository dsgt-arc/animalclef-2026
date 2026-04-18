"""Low-overhead JSONL timing helpers for optional pipeline profiling."""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


def timing_path() -> str:
    return os.environ.get("ANIMALCLEF_TIMING_PATH", "").strip()


def timing_enabled() -> bool:
    return bool(timing_path())


@contextmanager
def timed_event(event: str, **fields: Any) -> Iterator[None]:
    start = time.perf_counter()
    try:
        yield
    finally:
        path = timing_path()
        if path:
            payload = {
                "event": event,
                "duration_s": round(time.perf_counter() - start, 6),
                **fields,
            }
            out_path = Path(path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "a") as f:
                f.write(json.dumps(payload, sort_keys=True) + "\n")


def load_timing_events(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events


def summarize_timing(path: str | os.PathLike[str]) -> dict[str, Any]:
    events = load_timing_events(path)
    by_event = defaultdict(float)
    by_event_species = defaultdict(float)
    total = 0.0
    for event in events:
        duration = float(event.get("duration_s", 0.0))
        name = str(event.get("event", "unknown"))
        species = str(event.get("species", "global"))
        total += duration
        by_event[name] += duration
        by_event_species[f"{species}:{name}"] += duration

    sorted_events = sorted(by_event.items(), key=lambda kv: (-kv[1], kv[0]))
    sorted_event_species = sorted(
        by_event_species.items(), key=lambda kv: (-kv[1], kv[0])
    )
    return {
        "total_timed_s": round(total, 6),
        "events": [
            {"event": name, "duration_s": round(duration, 6)}
            for name, duration in sorted_events
        ],
        "species_events": [
            {"species_event": name, "duration_s": round(duration, 6)}
            for name, duration in sorted_event_species
        ],
    }


def event_share_map(summary: dict[str, Any]) -> dict[str, float]:
    total = float(summary.get("total_timed_s", 0.0))
    if total <= 0:
        return {}
    return {
        row["event"]: float(row["duration_s"]) / total
        for row in summary.get("events", [])
    }


def share_l1_distance(left: dict[str, Any], right: dict[str, Any]) -> float:
    """L1 distance between normalized event-share profiles."""
    a = event_share_map(left)
    b = event_share_map(right)
    keys = set(a) | set(b)
    return float(sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in keys))
