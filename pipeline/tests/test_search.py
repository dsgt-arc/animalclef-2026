"""Tests for Bayesian Lynx threshold suggestion helpers."""

from __future__ import annotations

import json

from animalclef.search import (
    LYNX_ORIGINAL_ANCHOR,
    config_signature,
    decode_lynx_point,
    encode_lynx_config,
    expected_improvement,
    load_search_results,
    stable_candidate_name,
    suggest_lynx_candidates,
    write_candidates_jsonl,
)


def _make_result(
    name: str,
    ari_mean: float,
    *,
    leiden_seed_count: int | None = None,
    **lynx_overrides,
):
    lynx_cfg = {
        "tau_core": 0.89,
        "tau_expand": 0.84,
        "leiden_resolution": 0.005,
        "leiden_edge_floor": 0.76,
        "known_attach_p": 0.94,
        "known_attach_margin": 0.04,
        "known_attach_support": 2,
        "min_common_nbrs": 2,
    }
    lynx_cfg.update(lynx_overrides)
    out = {
        "candidate_name": name,
        "ari_mean": ari_mean,
        "effective_config": {
            "LynxID2025": lynx_cfg,
            "SalamanderID2025": {},
            "SeaTurtleID2022": {},
            "TexasHornedLizards": {},
        },
    }
    if leiden_seed_count is not None:
        out["leiden_seed_count"] = int(leiden_seed_count)
    return out


def test_encode_decode_round_trip_preserves_signature():
    cfg = {
        "tau_core": 0.87,
        "tau_expand": 0.82,
        "leiden_resolution": 0.002,
        "leiden_edge_floor": 0.74,
        "known_attach_p": 0.92,
        "known_attach_margin": 0.02,
        "known_attach_support": 1,
        "min_common_nbrs": 2,
    }

    decoded = decode_lynx_point(encode_lynx_config(cfg))

    assert config_signature(decoded) == config_signature(cfg)


def test_expected_improvement_prefers_better_mean_with_similar_uncertainty():
    ei = expected_improvement(
        mean=[0.50, 0.48],
        std=[0.02, 0.02],
        best=0.49,
    )

    assert ei[0] > ei[1]


def test_load_search_results_can_filter_on_seed_count(tmp_path):
    results_path = tmp_path / "results.jsonl"
    rows = [
        _make_result("single", 0.48),
        _make_result("multi-a", 0.50, leiden_seed_count=5),
        _make_result("multi-b", 0.47, leiden_seed_count=5),
    ]
    results_path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    filtered = load_search_results(results_path, required_seed_count=5)

    assert [row["candidate_name"] for row in filtered] == ["multi-a", "multi-b"]


def test_stable_candidate_name_depends_on_config_signature():
    cfg_a = dict(LYNX_ORIGINAL_ANCHOR)
    cfg_b = dict(LYNX_ORIGINAL_ANCHOR)
    cfg_b["tau_core"] = 0.91

    assert stable_candidate_name("lynx-bayes", cfg_a) == stable_candidate_name(
        "lynx-bayes", cfg_a
    )
    assert stable_candidate_name("lynx-bayes", cfg_a) != stable_candidate_name(
        "lynx-bayes", cfg_b
    )


def test_suggest_lynx_candidates_writes_novel_candidates(tmp_path):
    results_path = tmp_path / "results.jsonl"
    rows = [
        _make_result("baseline", 0.48, leiden_seed_count=5),
        _make_result(
            "winner",
            0.50,
            leiden_seed_count=5,
            tau_core=0.87,
            tau_expand=0.82,
            leiden_resolution=0.002,
            leiden_edge_floor=0.74,
            known_attach_p=0.92,
            known_attach_margin=0.02,
            known_attach_support=1,
        ),
        _make_result(
            "other",
            0.47,
            leiden_seed_count=5,
            tau_core=0.91,
            tau_expand=0.85,
            leiden_resolution=0.008,
            leiden_edge_floor=0.77,
        ),
    ]
    results_path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    candidates = suggest_lynx_candidates(
        results_path,
        batch_size=3,
        sample_size=128,
        seed=7,
        include_baseline=True,
        include_anchor=True,
        required_seed_count=5,
    )

    assert candidates[0] == {"name": "baseline-prod-config"}
    assert candidates[1] == {
        "name": "anchor-2026-04-18",
        "species": {"LynxID2025": LYNX_ORIGINAL_ANCHOR},
    }
    assert len(candidates) == 5
    seen = {config_signature(row["effective_config"]["LynxID2025"]) for row in rows}
    for candidate in candidates[2:]:
        sig = config_signature(candidate["species"]["LynxID2025"])
        assert sig not in seen
        assert candidate["name"].startswith("lynx-bayes-")

    out_path = tmp_path / "candidates.jsonl"
    write_candidates_jsonl(candidates, out_path)
    written = [json.loads(line) for line in out_path.read_text().splitlines()]
    assert written[0]["name"] == "baseline-prod-config"
    assert written[1]["name"] == "anchor-2026-04-18"
