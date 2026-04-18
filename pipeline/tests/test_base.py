"""Tests for base.py helpers: atomic_write_path and species_cfg YAML caching."""

from __future__ import annotations

import os

import pytest
import yaml

from animalclef.tasks.base import BaseTask, _load_yaml_cached, atomic_write_path


class _StubTask(BaseTask):
    """Bare BaseTask subclass used to exercise species_cfg without task I/O."""


class TestAtomicWritePath:
    def test_success_renames_temp_to_final(self, tmp_path):
        final = tmp_path / "out.bin"
        with atomic_write_path(str(final)) as tmp:
            assert tmp != str(final)
            assert os.path.dirname(tmp) == str(tmp_path)
            with open(tmp, "wb") as f:
                f.write(b"payload")
        assert final.exists()
        assert final.read_bytes() == b"payload"

    def test_failure_leaves_final_untouched(self, tmp_path):
        final = tmp_path / "out.bin"
        final.write_bytes(b"existing")

        with pytest.raises(RuntimeError, match="boom"):
            with atomic_write_path(str(final)) as tmp:
                with open(tmp, "wb") as f:
                    f.write(b"partial")
                raise RuntimeError("boom")

        # Original file preserved; temp removed.
        assert final.read_bytes() == b"existing"
        siblings = list(tmp_path.iterdir())
        assert [s.name for s in siblings] == ["out.bin"]

    def test_failure_without_existing_file_leaves_nothing(self, tmp_path):
        final = tmp_path / "out.bin"
        with pytest.raises(RuntimeError):
            with atomic_write_path(str(final)) as tmp:
                with open(tmp, "wb") as f:
                    f.write(b"partial")
                raise RuntimeError("boom")
        assert not final.exists()
        assert list(tmp_path.iterdir()) == []

    def test_creates_parent_directory(self, tmp_path):
        final = tmp_path / "nested" / "deeper" / "out.bin"
        with atomic_write_path(str(final)) as tmp:
            with open(tmp, "wb") as f:
                f.write(b"x")
        assert final.exists()

    def test_temp_path_is_sibling_of_final(self, tmp_path):
        """Rename must be same-filesystem to stay atomic."""
        final = tmp_path / "out.bin"
        with atomic_write_path(str(final)) as tmp:
            assert os.path.dirname(tmp) == os.path.dirname(str(final))
            with open(tmp, "wb") as f:
                f.write(b"x")

    def test_overwrites_existing_file(self, tmp_path):
        final = tmp_path / "out.bin"
        final.write_bytes(b"old")
        with atomic_write_path(str(final)) as tmp:
            with open(tmp, "wb") as f:
                f.write(b"new")
        assert final.read_bytes() == b"new"


class TestLoadYamlCached:
    def test_reads_yaml(self, tmp_path):
        path = tmp_path / "cfg.yaml"
        path.write_text(yaml.safe_dump({"a": 1}))
        assert _load_yaml_cached(str(path)) == {"a": 1}

    def test_memoizes_on_path(self, tmp_path):
        path = tmp_path / "cfg.yaml"
        path.write_text(yaml.safe_dump({"a": 1}))
        # First load populates the cache.
        first = _load_yaml_cached(str(path))
        # Rewrite the file; cache should still return the original payload.
        path.write_text(yaml.safe_dump({"a": 999}))
        second = _load_yaml_cached(str(path))
        assert first == second == {"a": 1}
        _load_yaml_cached.cache_clear()


class TestSpeciesCfgUsesCache:
    def test_repeated_species_cfg_reads_yaml_once(self, tmp_path, monkeypatch):
        path = tmp_path / "species_config.yaml"
        path.write_text(
            yaml.safe_dump(
                {
                    "defaults": {"image_size": 512},
                    "species": {"LynxID2025": {"image_size": 256}},
                }
            )
        )

        call_count = {"n": 0}
        import builtins

        real_open = builtins.open

        def counting_open(file, *args, **kwargs):
            if str(file) == str(path):
                call_count["n"] += 1
            return real_open(file, *args, **kwargs)

        monkeypatch.setattr(builtins, "open", counting_open)
        _load_yaml_cached.cache_clear()

        task = _StubTask(
            species="LynxID2025",
            data_root="/fake",
            artifact_root="/fake",
            config_path=str(path),
        )
        cfg1 = task.species_cfg()
        cfg2 = task.species_cfg()

        assert cfg1 == cfg2 == {"image_size": 256}
        assert call_count["n"] == 1
        _load_yaml_cached.cache_clear()
