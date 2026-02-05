import json
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Optional

import torch


def _cuda_sync_if_available(enabled: bool) -> None:
    """Synchronize CUDA to make wall-clock timings reflect async GPU work."""
    if enabled and torch.cuda.is_available():
        torch.cuda.synchronize()


class TimingRecorder:
    """
    Lightweight timing recorder for research runs.
    Uses perf_counter wall time; optionally CUDA-syncs around blocks for GPU correctness.
    """

    def __init__(self, sync_cuda: Optional[bool] = None):
        self.sync_cuda = torch.cuda.is_available() if sync_cuda is None else bool(sync_cuda)
        self.meta: Dict[str, object] = {}
        self.timings: List[Dict[str, object]] = []

    @contextmanager
    def block(self, name: str):
        rec: Dict[str, object] = {"name": name}
        _cuda_sync_if_available(self.sync_cuda)
        t0 = time.perf_counter()
        c0 = time.process_time()
        try:
            yield rec
        finally:
            _cuda_sync_if_available(self.sync_cuda)
            rec["wall_s"] = float(time.perf_counter() - t0)
            rec["cpu_s"] = float(time.process_time() - c0)
            self.timings.append(rec)

    def total_wall_s(self) -> float:
        for r in self.timings:
            if r.get("name") == "total" and isinstance(r.get("wall_s"), (float, int)):
                return float(r["wall_s"])
        return float(sum(float(r.get("wall_s") or 0.0) for r in self.timings))

    def as_dict(self) -> Dict[str, object]:
        return {
            "meta": self.meta,
            "timings": self.timings,
            "total_wall_s": self.total_wall_s(),
        }


def timing_json_path_for_output(output_path: str) -> str:
    p = Path(output_path)
    if p.suffix:
        return str(p.with_name(p.stem + "_timing.json"))
    return str(p.with_name(p.name + "_timing.json"))


def write_timing_json(output_path: str, payload: Dict[str, object]) -> str:
    timing_path = timing_json_path_for_output(output_path)
    Path(timing_path).parent.mkdir(parents=True, exist_ok=True)
    with open(timing_path, "w") as f:
        json.dump(payload, f, indent=2)
    return timing_path
