"""Tests for animalclef.models (cache logic, no real weight loading)."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from animalclef import models


class _Dummy(nn.Module):
    def forward(self, x):
        return x


@pytest.fixture(autouse=True)
def _clear_cache():
    """Each test starts with an empty model cache."""
    models.clear_model_cache()
    yield
    models.clear_model_cache()


def test_unknown_model_type_raises():
    with pytest.raises(ValueError, match="Unknown model_type"):
        models.get_model("not-a-real-model", device=torch.device("cpu"))


def test_model_cache_hit(monkeypatch):
    """Second call returns the exact same object without re-instantiating."""
    call_count = {"n": 0}

    def _fake_miewid():
        call_count["n"] += 1
        return _Dummy()

    # Bypass the heavy HuggingFace download by swapping the wrapper constructor.
    monkeypatch.setattr(models, "MiewIDWrapper", _fake_miewid)

    m1 = models.get_model("miewid", device=torch.device("cpu"))
    m2 = models.get_model("miewid", device=torch.device("cpu"))

    assert m1 is m2
    assert call_count["n"] == 1


def test_model_returned_in_eval_mode(monkeypatch):
    monkeypatch.setattr(models, "MegaDescriptorWrapper", lambda: _Dummy())
    m = models.get_model("megadescriptor", device=torch.device("cpu"))
    assert m.training is False


def test_get_global_transform_composes_expected_ops():
    transform = models.get_global_transform("miewid", 256)
    # SquarePad -> Resize -> ToTensor -> Normalize == 4 ops.
    assert len(transform.transforms) == 4


def test_get_global_transform_unknown_model_raises():
    with pytest.raises(KeyError):
        models.get_global_transform("not-a-model", 256)
