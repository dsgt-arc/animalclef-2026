from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import time

import pandas as pd


CACHE_MANIFEST_NAME = "manifest.csv"
CACHE_SUMMARY_NAME = "cache_summary.json"
CACHE_DONE_NAME = "done.ok"
CACHE_LOCK_DIRNAME = ".build.lock"


def cache_manifest_path(cache_dir: str | Path) -> Path:
    return Path(cache_dir).expanduser() / CACHE_MANIFEST_NAME


def cache_summary_path(cache_dir: str | Path) -> Path:
    return Path(cache_dir).expanduser() / CACHE_SUMMARY_NAME


def cache_done_path(cache_dir: str | Path) -> Path:
    return Path(cache_dir).expanduser() / CACHE_DONE_NAME


def cache_is_ready(cache_dir: str | Path) -> bool:
    cache_dir = Path(cache_dir).expanduser()
    return cache_manifest_path(cache_dir).exists() and cache_done_path(cache_dir).exists()


def load_preprocessed_cache_manifest(cache_dir: str | Path) -> pd.DataFrame:
    manifest_path = cache_manifest_path(cache_dir)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Preprocessed cache manifest not found: {manifest_path}")
    frame = pd.read_csv(manifest_path)
    if "cache_index" in frame.columns:
        frame = frame.sort_values("cache_index").reset_index(drop=True)
    return frame


def load_preprocessed_cache_summary(cache_dir: str | Path) -> dict[str, object]:
    summary_path = cache_summary_path(cache_dir)
    if not summary_path.exists():
        return {}
    return json.loads(summary_path.read_text(encoding="utf-8"))


def write_json(path: str | Path, payload: dict[str, object]) -> None:
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


@contextmanager
def acquire_cache_lock(
    cache_dir: str | Path,
    *,
    poll_seconds: float = 2.0,
    timeout_seconds: float = 14_400.0,
):
    cache_dir = Path(cache_dir).expanduser()
    cache_dir.mkdir(parents=True, exist_ok=True)
    lock_dir = cache_dir / CACHE_LOCK_DIRNAME
    deadline = time.monotonic() + float(timeout_seconds)
    while True:
        try:
            lock_dir.mkdir()
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for preprocessing cache lock: {lock_dir}")
            time.sleep(float(poll_seconds))
    try:
        yield
    finally:
        try:
            lock_dir.rmdir()
        except FileNotFoundError:
            pass
