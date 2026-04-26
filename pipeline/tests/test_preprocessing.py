from __future__ import annotations

import pytest
from PIL import Image

from animalclef.tasks.preprocessing import (
    PreprocessSplitImages,
    apply_preprocess_step,
    get_preprocess_steps,
    preprocessing_enabled,
)


COMMON = dict(data_root="/fake/data", artifact_root="/fake/artifacts")


def test_get_preprocess_steps_empty_when_missing():
    assert get_preprocess_steps({}) == []
    assert preprocessing_enabled({}) is False


def test_get_preprocess_steps_requires_op_key():
    with pytest.raises(ValueError, match="missing required key 'op'"):
        get_preprocess_steps({"preprocess_steps": [{"min_shorter_side": 128}]})


def test_upscale_op_resizes_small_image():
    img = Image.new("RGB", (64, 96), color="white")
    out, changed = apply_preprocess_step(
        img,
        {"op": "upscale", "min_shorter_side": 128, "resample": "lanczos"},
    )
    assert changed is True
    assert out.size == (128, 192)


def test_upscale_op_skips_large_image():
    img = Image.new("RGB", (256, 300), color="white")
    out, changed = apply_preprocess_step(
        img,
        {"op": "upscale", "min_shorter_side": 128, "resample": "bicubic"},
    )
    assert changed is False
    assert out.size == (256, 300)


def test_drct_upscale_uses_model_backend_and_target_resize(monkeypatch):
    img = Image.new("RGB", (64, 96), color="white")

    monkeypatch.setattr(
        "animalclef.tasks.preprocessing._download_drct_weights",
        lambda weights_dir: weights_dir / "DRCT-L_X4.pth",
    )
    monkeypatch.setattr(
        "animalclef.tasks.preprocessing._load_drct_model_cached",
        lambda weights_path, device: object(),
    )

    def fake_sr(model, pil_img, device, max_input_dim):
        assert device == "cuda"
        assert max_input_dim == 512
        return pil_img.resize((pil_img.size[0] * 4, pil_img.size[1] * 4), Image.BICUBIC)

    monkeypatch.setattr("animalclef.tasks.preprocessing._drct_sr_image", fake_sr)

    out, changed = apply_preprocess_step(
        img,
        {
            "op": "drct_upscale",
            "min_shorter_side": 128,
            "target_shorter_side": 128,
            "max_input_dim": 512,
        },
        runtime={"device": "cuda", "weights_dir": "/tmp/drct-weights"},
    )
    assert changed is True
    assert out.size == (128, 192)


def test_unknown_preprocess_op_raises():
    img = Image.new("RGB", (64, 64), color="white")
    with pytest.raises(ValueError, match="Unsupported preprocessing op"):
        apply_preprocess_step(img, {"op": "definitely_unknown"})


def test_preprocess_split_output_path():
    task = PreprocessSplitImages(species="SeaTurtleID2022", split="test", **COMMON)
    assert "SeaTurtleID2022/preprocess/test/manifest.parquet" in task.output().path
    assert str(task.summary_output_path()).endswith(
        "SeaTurtleID2022/preprocess/test/summary.json"
    )
