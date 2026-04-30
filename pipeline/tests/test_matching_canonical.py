"""Tests for canonical-UV path-map handling and fail-loudly semantics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from animalclef.tasks.matching import (
    CanonicalViewSelectingStore,
    LocalFeatureStore,
    build_canonical_view_path_map_from_manifest,
    build_path_map_from_manifest,
    canonical_synthetic_path,
    filter_topk_by_validity,
)
from animalclef.tasks.retrieval import (
    build_neighbor_sets,
    directed_pairs,
    unique_sym_pairs,
)


# ── build_path_map_from_manifest ────────────────────────────────────────────


def _manifest_with_canonical():
    return pd.DataFrame(
        [
            {
                "path": "lynx_001/img_a.jpg",
                "processed_path": "/data/lynx_001/img_a.jpg",
                "canonical_uv_path": "/uv/lynx_001/img_a.png",
                "canonical_uv_failed": False,
            },
            {
                "path": "lynx_001/img_b.jpg",
                "processed_path": "/data/lynx_001/img_b.jpg",
                "canonical_uv_path": None,
                "canonical_uv_failed": True,
            },
            {
                "path": "lynx_002/img_c.jpg",
                "processed_path": "/data/lynx_002/img_c.jpg",
                "canonical_uv_path": "/uv/lynx_002/img_c.png",
                "canonical_uv_failed": False,
            },
        ]
    )


def test_canonical_path_map_omits_failed_rows():
    out = build_path_map_from_manifest(
        _manifest_with_canonical(), use_canonical_uv=True
    )
    assert out == {
        "lynx_001/img_a.jpg": "/uv/lynx_001/img_a.png",
        "lynx_002/img_c.jpg": "/uv/lynx_002/img_c.png",
    }
    # The failed image is deliberately absent — RunLocalMatching is expected
    # to filter pairs touching it upstream.
    assert "lynx_001/img_b.jpg" not in out


def test_default_path_map_uses_processed_path():
    out = build_path_map_from_manifest(
        _manifest_with_canonical(), use_canonical_uv=False
    )
    # All rows present; processed_path source.
    assert len(out) == 3
    assert out["lynx_001/img_a.jpg"] == "/data/lynx_001/img_a.jpg"


def test_canonical_required_column_missing_raises():
    df = pd.DataFrame([{"path": "x.jpg", "processed_path": "/data/x.jpg"}])
    with pytest.raises(RuntimeError, match="canonical_uv_path"):
        build_path_map_from_manifest(df, use_canonical_uv=True)


def test_canonical_view_path_map_builds_synthetic_entries():
    manifest = pd.DataFrame(
        [
            {
                "path": "a.jpg",
                "canonical_uv_path": "/uv/a_az090.png",
                "canonical_uv_paths": '{"az090":"/uv/a_az090.png","az270":"/uv/a_az270.png"}',
                "canonical_uv_failed": False,
            }
        ]
    )
    synthetic: dict[str, str] = {}
    view_map = build_canonical_view_path_map_from_manifest(
        manifest, synthetic_out=synthetic
    )

    assert view_map == {
        "a.jpg": {
            "az090": canonical_synthetic_path("a.jpg", "az090"),
            "az270": canonical_synthetic_path("a.jpg", "az270"),
        }
    }
    assert synthetic[canonical_synthetic_path("a.jpg", "az270")] == "/uv/a_az270.png"


def test_canonical_view_selecting_store_uses_best_histogram():
    class _Base:
        def __init__(self):
            self.calls = []
            self.images = {
                "a90": torch.zeros(3, 8, 8) + 0.15,
                "b90": torch.zeros(3, 8, 8) + 0.15,
                "a270": torch.zeros(3, 8, 8) + 0.15,
                "b270": torch.zeros(3, 8, 8) + 0.15,
            }
            self.images["a90"][:, 2:6, 2:6] = 0.9
            self.images["b90"][:, 2:6, 2:6] = 0.1
            self.images["a270"][:, 2:6, 2:6] = 0.75
            self.images["b270"][:, 2:6, 2:6] = 0.75

        def get_image(self, path):
            return self.images[path]

        def summarize_pair(self, path0, path1):
            self.calls.append((path0, path1))
            return {"lg_disk_n": 1}

    base = _Base()
    store = CanonicalViewSelectingStore(
        base,
        {
            "a.jpg": {"az090": "a90", "az270": "a270"},
            "b.jpg": {"az090": "b90", "az270": "b270"},
        },
    )

    assert store.summarize_pair("a.jpg", "b.jpg") == {"lg_disk_n": 1}
    assert base.calls == [("a270", "b270")]


def test_path_map_accumulates_across_calls():
    """Same out= dict accepts both train and test manifests."""
    test_mf = _manifest_with_canonical()
    train_mf = pd.DataFrame(
        [
            {
                "path": "lynx_t/img.jpg",
                "processed_path": "/data/lynx_t/img.jpg",
                "canonical_uv_path": "/uv/lynx_t/img.png",
                "canonical_uv_failed": False,
            },
        ]
    )
    out: dict = {}
    build_path_map_from_manifest(test_mf, use_canonical_uv=True, out=out)
    build_path_map_from_manifest(train_mf, use_canonical_uv=True, out=out)
    assert "lynx_001/img_a.jpg" in out
    assert "lynx_t/img.jpg" in out


# ── LocalFeatureStore strict mode ────────────────────────────────────────────


def test_resolve_path_strict_mode_raises_on_missing_key(tmp_path):
    """In require_path_map mode, a missing rel_path must not silently fall
    back to data_root — that would cause LightGlue to match a canonical UV
    PNG against a raw camera-trap frame and produce junk scores."""
    store = LocalFeatureStore(
        root_dir=str(tmp_path),
        max_side=64,
        max_kp=8,
        active_branches=(),
        device=torch.device("cpu"),
        path_map={"img_a.jpg": "/uv/img_a.png"},
        require_path_map=True,
    )
    # Mapped key resolves cleanly.
    assert store._resolve_path("img_a.jpg") == "/uv/img_a.png"
    # Unmapped key raises rather than falling back.
    with pytest.raises(KeyError, match="not present in path_map"):
        store._resolve_path("img_missing.jpg")


def test_resolve_path_default_mode_falls_back(tmp_path):
    """Without require_path_map, the legacy fallthrough is preserved."""
    store = LocalFeatureStore(
        root_dir=str(tmp_path),
        max_side=64,
        max_kp=8,
        active_branches=(),
        device=torch.device("cpu"),
        path_map={"img_a.jpg": "/processed/img_a.png"},
    )
    assert store._resolve_path("img_a.jpg") == "/processed/img_a.png"
    # Unmapped key falls back to root_dir resolution (legacy behaviour).
    resolved = store._resolve_path("img_missing.jpg")
    assert resolved.endswith("img_missing.jpg")


def test_resolve_path_empty_string_treated_as_missing(tmp_path):
    """A manifest with empty-string canonical_uv_path triggers strict mode."""
    store = LocalFeatureStore(
        root_dir=str(tmp_path),
        max_side=64,
        max_kp=8,
        active_branches=(),
        device=torch.device("cpu"),
        path_map={"img_a.jpg": ""},
        require_path_map=True,
    )
    with pytest.raises(KeyError, match="not present in path_map"):
        store._resolve_path("img_a.jpg")


def test_load_rgb_tensor_strict_mode_reraises(tmp_path):
    """In strict mode, a missing image must raise rather than substitute a blank."""
    from animalclef.tasks.matching import load_rgb_tensor

    missing = tmp_path / "does_not_exist.png"
    # Default mode: blank fallback.
    blank = load_rgb_tensor(str(missing), max_side=64, strict=False)
    assert blank.shape == (3, 64, 64)
    # Strict mode: re-raise.
    with pytest.raises((OSError, FileNotFoundError)):
        load_rgb_tensor(str(missing), max_side=64, strict=True)


# ── filter_topk_by_validity ─────────────────────────────────────────────────


def test_filter_topk_keeps_valid_in_order():
    """Valid neighbours stay in their original ranking order."""
    knn_idx = np.array([[10, 20, 30, 40, 50]], dtype=np.int64)
    knn_sim = np.array([[0.9, 0.8, 0.7, 0.6, 0.5]], dtype=np.float32)
    valid = frozenset({10, 30, 50})

    out_idx, out_sim = filter_topk_by_validity(knn_idx, knn_sim, valid, k=3)

    np.testing.assert_array_equal(out_idx, [[10, 30, 50]])
    np.testing.assert_allclose(out_sim, [[0.9, 0.7, 0.5]])


def test_filter_topk_backfills_when_top_invalid():
    """Top-k of original is invalid; valid lower-ranked entries fill the slots."""
    knn_idx = np.array([[10, 20, 30, 40, 50]], dtype=np.int64)
    knn_sim = np.array([[0.9, 0.8, 0.7, 0.6, 0.5]], dtype=np.float32)
    # Only the last two are valid.
    valid = frozenset({40, 50})

    out_idx, out_sim = filter_topk_by_validity(knn_idx, knn_sim, valid, k=2)

    np.testing.assert_array_equal(out_idx, [[40, 50]])
    np.testing.assert_allclose(out_sim, [[0.6, 0.5]])


def test_filter_topk_pads_with_sentinel_when_few_valid():
    """When fewer than k valid candidates exist, pad with -1 / 0.0."""
    knn_idx = np.array([[10, 20, 30]], dtype=np.int64)
    knn_sim = np.array([[0.9, 0.8, 0.7]], dtype=np.float32)
    valid = frozenset({10})

    out_idx, out_sim = filter_topk_by_validity(knn_idx, knn_sim, valid, k=3)

    np.testing.assert_array_equal(out_idx, [[10, -1, -1]])
    np.testing.assert_allclose(out_sim, [[0.9, 0.0, 0.0]])


def test_filter_topk_composes_with_unique_sym_pairs():
    """End-to-end: filter_topk + unique_sym_pairs + endpoint filter.

    This mirrors the exact composition RunLocalMatching uses for tt pairs
    in canonical mode. Verifies that no pair has an invalid endpoint —
    including the case where unique_sym_pairs iterates an invalid row's
    valid neighbours (which would emit (1, valid_j) without the endpoint
    filter).
    """
    knn_idx = np.array(
        [
            [1, 2, 3],
            [2, 3, 0],  # row 1 is invalid; its neighbours are all valid
            [0, 1, 3],
            [0, 2, 1],
        ],
        dtype=np.int64,
    )
    knn_sim = np.full(knn_idx.shape, 0.5, dtype=np.float32)
    valid = frozenset({0, 2, 3})  # image 1 dropped

    f_idx, f_sim = filter_topk_by_validity(knn_idx, knn_sim, valid, k=3)
    pairs = unique_sym_pairs(f_idx, f_sim)
    # The endpoint filter is essential — filter_topk drops invalid
    # neighbours per row but unique_sym_pairs still iterates row 1.
    pairs = [p for p in pairs if p[0] in valid and p[1] in valid]

    endpoints = {ep for p in pairs for ep in (p[0], p[1])}
    assert 1 not in endpoints, "image 1 has failed UV; no pair may touch it"
    # Sanity: surviving pairs span valid identities.
    assert endpoints.issubset(valid)
    assert len(pairs) > 0


def test_neighbor_set_intersection_drops_phantom_neighbours():
    """A: tt_nbrs[i] & valid_test_idx removes unmapped neighbours."""
    knn_idx = np.array(
        [
            [1, 2, 3, 4],
            [0, 2, 3, 4],
            [0, 1, 3, 4],
            [0, 1, 2, 4],
            [0, 1, 2, 3],
        ],
        dtype=np.int64,
    )
    nbrs = build_neighbor_sets(knn_idx)
    valid = frozenset({0, 2, 4})  # 1 and 3 dropped

    filtered = [s & valid for s in nbrs]
    # Image 0's neighbours were {1,2,3,4}; after filter {2,4}.
    assert filtered[0] == {2, 4}
    # Image 2's neighbours were {0,1,3,4}; after filter {0,4}.
    assert filtered[2] == {0, 4}
    # Image 1 (invalid) is still in `filtered` but shouldn't be referenced
    # — RunLocalMatching iterates over valid pairs only.
    assert filtered[1] == {0, 2, 4}


def test_directed_pairs_filtered_for_tg():
    """E: filter test→train pairs by both endpoint validity, with sentinel guard."""
    # 2 test images, 4 train images; only train 0 and 2 have valid UV.
    tg_idx = np.array(
        [
            [0, 1, 2, 3],
            [3, 2, 1, 0],
        ],
        dtype=np.int64,
    )
    tg_sim = np.full(tg_idx.shape, 0.5, dtype=np.float32)
    valid_train = frozenset({0, 2})
    valid_test = frozenset({0, 1})  # both test images are valid

    f_idx, f_sim = filter_topk_by_validity(tg_idx, tg_sim, valid_train, k=2)
    pairs = directed_pairs(f_idx, f_sim)
    pairs = [p for p in pairs if p[0] in valid_test and p[1] >= 0]

    # Every emitted pair must touch a valid train neighbour and a valid test.
    for i, j, _, _ in pairs:
        assert i in valid_test
        assert j in valid_train
