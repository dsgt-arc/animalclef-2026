"""Tests for LocalFeatureStore LRU cache behaviour (no GPU)."""

from __future__ import annotations

import pytest
import torch

from animalclef.tasks.matching import LocalFeatureStore


@pytest.fixture
def _patched_store(monkeypatch, tmp_path):
    """LocalFeatureStore with stubbed image loader and no real branches."""
    load_calls: list[str] = []

    def fake_load_rgb_tensor(abs_path, max_side=None, strict=False):
        load_calls.append(abs_path)
        return torch.zeros((3, 16, 16), dtype=torch.float32)

    monkeypatch.setattr(
        "animalclef.tasks.matching.load_rgb_tensor", fake_load_rgb_tensor
    )

    store = LocalFeatureStore(
        root_dir=str(tmp_path),
        max_side=256,
        max_kp=16,
        active_branches=(),  # no branches -> skip heavy imports
        device=torch.device("cpu"),
        image_cache_size=2,
        feature_cache_size=3,
    )
    return store, load_calls


class TestImageCacheLRU:
    def test_cache_hit_does_not_reload(self, _patched_store):
        store, load_calls = _patched_store
        store.get_image("a.jpg")
        store.get_image("a.jpg")
        assert len(load_calls) == 1

    def test_cache_evicts_oldest_when_full(self, _patched_store):
        store, load_calls = _patched_store
        store.get_image("a.jpg")
        store.get_image("b.jpg")
        # Cap is 2; inserting c evicts a (least recently used).
        store.get_image("c.jpg")
        assert "a.jpg" not in store.image_cache
        assert "b.jpg" in store.image_cache
        assert "c.jpg" in store.image_cache

    def test_access_refreshes_lru_order(self, _patched_store):
        store, _ = _patched_store
        store.get_image("a.jpg")
        store.get_image("b.jpg")
        # Access a again -> a becomes most-recent, b becomes eviction candidate.
        store.get_image("a.jpg")
        store.get_image("c.jpg")
        assert "a.jpg" in store.image_cache
        assert "b.jpg" not in store.image_cache

    def test_zero_cache_size_disables_eviction(self, monkeypatch, tmp_path):
        monkeypatch.setattr(
            "animalclef.tasks.matching.load_rgb_tensor",
            lambda *a, **k: torch.zeros((3, 4, 4)),
        )
        store = LocalFeatureStore(
            root_dir=str(tmp_path),
            max_side=64,
            max_kp=8,
            active_branches=(),
            device=torch.device("cpu"),
            image_cache_size=0,
            feature_cache_size=0,
        )
        for i in range(10):
            store.get_image(f"img_{i}.jpg")
        assert len(store.image_cache) == 10


class TestFeatureCacheLRU:
    def test_feature_cache_size_caps_entries(self, monkeypatch, tmp_path):
        monkeypatch.setattr(
            "animalclef.tasks.matching.load_rgb_tensor",
            lambda *a, **k: torch.zeros((3, 4, 4)),
        )
        store = LocalFeatureStore(
            root_dir=str(tmp_path),
            max_side=64,
            max_kp=8,
            active_branches=(),
            device=torch.device("cpu"),
            image_cache_size=16,
            feature_cache_size=2,
        )
        # Inject a fake extractor to avoid the GPU branch.
        monkeypatch.setattr(
            store, "_extract", lambda rel_path, branch: {"path": rel_path}
        )
        store.get("a.jpg", "lg_superpoint")
        store.get("b.jpg", "lg_superpoint")
        store.get("c.jpg", "lg_superpoint")  # evicts ("a.jpg", "lg_superpoint")
        assert ("a.jpg", "lg_superpoint") not in store.feature_cache
        assert len(store.feature_cache) == 2
