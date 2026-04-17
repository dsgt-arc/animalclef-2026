from __future__ import annotations

import json

from animalclef.timing import share_l1_distance, summarize_timing


def test_summarize_timing_aggregates(tmp_path):
    path = tmp_path / "timing.jsonl"
    rows = [
        {"event": "extract", "duration_s": 3.0, "species": "LynxID2025"},
        {"event": "extract", "duration_s": 1.0, "species": "SeaTurtleID2022"},
        {"event": "match", "duration_s": 2.0, "species": "LynxID2025"},
    ]
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    summary = summarize_timing(path)
    assert summary["total_timed_s"] == 6.0
    assert summary["events"][0]["event"] == "extract"
    assert summary["events"][0]["duration_s"] == 4.0


def test_share_l1_distance_zero_for_identical_profiles():
    summary = {
        "total_timed_s": 10.0,
        "events": [
            {"event": "extract", "duration_s": 6.0},
            {"event": "match", "duration_s": 4.0},
        ],
    }
    assert share_l1_distance(summary, summary) == 0.0
