"""Tests for cached threshold-sweep helpers."""

from __future__ import annotations

import json

from animalclef.sweep import (
    aggregate_seed_results,
    append_results,
    build_effective_species_config,
    load_candidates,
    parse_leiden_seeds,
    result_to_row,
    run_threshold_sweep,
)


def test_load_candidates_skips_blank_and_comment_lines(tmp_path):
    path = tmp_path / "candidates.jsonl"
    path.write_text(
        "\n# baseline\n"
        '{"name": "baseline"}\n'
        '{"name": "lynx", "species": {"LynxID2025": {"tau_core": 0.94}}}\n'
    )

    out = load_candidates(path)

    assert [row["name"] for row in out] == ["baseline", "lynx"]


def test_build_effective_species_config_applies_default_and_species_overrides():
    base = {
        "LynxID2025": {"tau_core": 0.93, "tau_expand": 0.88, "known_attach_p": 0.94},
        "SeaTurtleID2022": {
            "tau_core": 0.92,
            "tau_expand": 0.85,
            "known_attach_p": 0.93,
        },
    }
    candidate = {
        "defaults": {"known_attach_p": 0.95},
        "species": {"LynxID2025": {"tau_core": 0.96}},
    }

    lynx = build_effective_species_config(base, candidate, "LynxID2025")
    turtle = build_effective_species_config(base, candidate, "SeaTurtleID2022")

    assert lynx["tau_core"] == 0.96
    assert lynx["tau_expand"] == 0.88
    assert lynx["known_attach_p"] == 0.95
    assert turtle["tau_core"] == 0.92
    assert turtle["known_attach_p"] == 0.95


def test_parse_leiden_seeds_handles_blank_and_csv():
    assert parse_leiden_seeds("") == []
    assert parse_leiden_seeds(None) == []
    assert parse_leiden_seeds("42, 7,123") == [42, 7, 123]


def test_aggregate_seed_results_uses_median_and_tracks_spread():
    out = aggregate_seed_results(
        [
            {
                "leiden_seed": 7,
                "truth_rows": 517.0,
                "ari_mean": 0.40,
                "ari_LynxID2025": 0.10,
                "n_clusters_LynxID2025": 70,
                "attached_components_LynxID2025": 9,
            },
            {
                "leiden_seed": 42,
                "truth_rows": 517.0,
                "ari_mean": 0.55,
                "ari_LynxID2025": 0.30,
                "n_clusters_LynxID2025": 60,
                "attached_components_LynxID2025": 8,
            },
            {
                "leiden_seed": 123,
                "truth_rows": 517.0,
                "ari_mean": 0.70,
                "ari_LynxID2025": 0.50,
                "n_clusters_LynxID2025": 50,
                "attached_components_LynxID2025": 7,
            },
        ]
    )

    assert out["leiden_seed_count"] == 3
    assert out["leiden_seeds"] == [7, 42, 123]
    assert out["ari_mean"] == 0.55
    assert out["ari_mean_min"] == 0.40
    assert out["ari_mean_max"] == 0.70
    assert out["ari_LynxID2025"] == 0.30
    assert out["n_clusters_LynxID2025"] == 60
    assert out["attached_components_LynxID2025"] == 8


def test_result_to_row_flattens_effective_config():
    result = {
        "timestamp_utc": "2026-04-18T05:00:00+00:00",
        "candidate_index": 0,
        "candidate_name": "baseline",
        "ari_mean": 0.45,
        "ari_mean_min": 0.40,
        "ari_mean_max": 0.50,
        "eval_wall_s": 1.23,
        "truth_rows": 517.0,
        "leiden_seed_count": 3,
        "leiden_seeds": [7, 42, 123],
        "config_path": "/tmp/species_config.yaml",
        "data_root": "/tmp/dev-root",
        "artifact_root": "/tmp/artifacts",
        "candidate": {"name": "baseline"},
        "effective_config": {
            "LynxID2025": {"tau_core": 0.93, "known_attach_p": 0.94},
            "SalamanderID2025": {},
            "SeaTurtleID2022": {},
            "TexasHornedLizards": {},
        },
        "ari_LynxID2025": 0.04,
        "ari_LynxID2025_min": 0.03,
        "ari_LynxID2025_max": 0.07,
        "eval_s_LynxID2025": 0.12,
        "n_clusters_LynxID2025": 50,
        "n_clusters_LynxID2025_min": 45,
        "n_clusters_LynxID2025_max": 55,
        "attached_components_LynxID2025": 10,
        "attached_components_LynxID2025_min": 8,
        "attached_components_LynxID2025_max": 12,
        "seed_results": [{"leiden_seed": 7, "ari_mean": 0.4}],
    }

    row = result_to_row(result)

    assert row["candidate_name"] == "baseline"
    assert row["ari_LynxID2025"] == 0.04
    assert row["ari_mean_min"] == 0.40
    assert row["leiden_seed_count"] == 3
    assert json.loads(row["leiden_seeds_json"]) == [7, 42, 123]
    assert row["LynxID2025.tau_core"] == 0.93
    assert row["LynxID2025.known_attach_p"] == 0.94
    assert json.loads(row["candidate_json"]) == {"name": "baseline"}


def test_run_threshold_sweep_can_select_best_by_primary_metric(tmp_path, monkeypatch):
    candidates_path = tmp_path / "candidates.jsonl"
    candidates_path.write_text('{"name": "a"}\n{"name": "b"}\n')

    monkeypatch.setattr(
        "animalclef.sweep.load_base_species_configs",
        lambda config_path: {
            "LynxID2025": {},
            "SalamanderID2025": {},
            "SeaTurtleID2022": {},
            "TexasHornedLizards": {},
        },
    )
    monkeypatch.setattr(
        "animalclef.sweep.load_cached_inputs",
        lambda data_root, artifact_root: {},
    )

    def fake_eval(candidate, idx, **kwargs):
        if candidate["name"] == "a":
            return {
                "timestamp_utc": "2026-04-18T05:00:00+00:00",
                "candidate_index": idx,
                "candidate_name": "a",
                "candidate": candidate,
                "config_path": "/tmp/species_config.yaml",
                "data_root": "/tmp/dev-root",
                "artifact_root": "/tmp/artifacts",
                "ari_mean": 0.80,
                "ari_mean_min": 0.40,
                "eval_wall_s": 1.0,
            }
        return {
            "timestamp_utc": "2026-04-18T05:00:00+00:00",
            "candidate_index": idx,
            "candidate_name": "b",
            "candidate": candidate,
            "config_path": "/tmp/species_config.yaml",
            "data_root": "/tmp/dev-root",
            "artifact_root": "/tmp/artifacts",
            "ari_mean": 0.70,
            "ari_mean_min": 0.60,
            "eval_wall_s": 1.0,
        }

    monkeypatch.setattr("animalclef.sweep.evaluate_candidate", fake_eval)

    summary = run_threshold_sweep(
        data_root="/tmp/dev-root",
        artifact_root="/tmp/artifacts",
        config_path="/tmp/species_config.yaml",
        candidates_jsonl=candidates_path,
        primary_metric="ari_mean_min",
    )

    assert summary["primary_metric"] == "ari_mean_min"
    assert summary["best"]["candidate_name"] == "b"


def test_append_results_supports_jsonl_and_csv(tmp_path):
    result = {
        "timestamp_utc": "2026-04-18T05:00:00+00:00",
        "candidate_index": 0,
        "candidate_name": "baseline",
        "ari_mean": 0.45,
        "eval_wall_s": 1.23,
        "truth_rows": 517.0,
        "config_path": "/tmp/species_config.yaml",
        "data_root": "/tmp/dev-root",
        "artifact_root": "/tmp/artifacts",
        "candidate": {"name": "baseline"},
        "effective_config": {
            "LynxID2025": {},
            "SalamanderID2025": {},
            "SeaTurtleID2022": {},
            "TexasHornedLizards": {},
        },
    }

    jsonl_path = tmp_path / "results.jsonl"
    csv_path = tmp_path / "results.csv"
    append_results(jsonl_path, [result])
    append_results(csv_path, [result])

    jsonl_lines = jsonl_path.read_text().strip().splitlines()
    csv_lines = csv_path.read_text().strip().splitlines()

    assert len(jsonl_lines) == 1
    assert json.loads(jsonl_lines[0])["candidate_name"] == "baseline"
    assert len(csv_lines) == 2
    assert csv_lines[0].startswith("timestamp_utc,candidate_index,candidate_name")
