from __future__ import annotations

from contextlib import contextmanager
import warnings

import torch
import torch.nn.functional as F

from .base import build_normalized_rgb_transform

MIEWID_DEFAULT_NAME = "miewid-msv3"
MIEWID_ALIASES = ("miewid", "miewid-msv3", "miew")
_MIEWID_MEAN = (0.485, 0.456, 0.406)
_MIEWID_STD = (0.229, 0.224, 0.225)


def _normalize_tied_weight_mapping(model: torch.nn.Module) -> None:
    tied_attr = getattr(model, "all_tied_weights_keys", None)
    if isinstance(tied_attr, dict):
        return
    if isinstance(tied_attr, set):
        model.all_tied_weights_keys = {key: None for key in tied_attr}
        return

    fallback = getattr(model, "_tied_weights_keys", None)
    if fallback is None:
        fallback = getattr(type(model), "_tied_weights_keys", None)

    if isinstance(fallback, dict):
        model.all_tied_weights_keys = dict(fallback)
    elif fallback:
        model.all_tied_weights_keys = {key: None for key in fallback}
    else:
        model.all_tied_weights_keys = {}


@contextmanager
def _patched_mark_tied_weights_as_initialized():
    import transformers.modeling_utils as modeling_utils

    original = modeling_utils.PreTrainedModel.mark_tied_weights_as_initialized

    def _patched(self_model, *args, **kwargs):
        _normalize_tied_weight_mapping(self_model)
        return original(self_model, *args, **kwargs)

    modeling_utils.PreTrainedModel.mark_tied_weights_as_initialized = _patched
    try:
        yield
    finally:
        modeling_utils.PreTrainedModel.mark_tied_weights_as_initialized = original


class MiewIdWrapper(torch.nn.Module):
    def __init__(self, model_tag: str):
        super().__init__()
        from transformers import AutoModel

        try:
            self.model = AutoModel.from_pretrained(
                model_tag,
                trust_remote_code=True,
                low_cpu_mem_usage=False,
            )
        except AttributeError as exc:
            if "all_tied_weights_keys" not in str(exc):
                raise

            warnings.warn(
                "Applied compatibility patch for miewid-msv3 remote model with current transformers version.",
                RuntimeWarning,
                stacklevel=2,
            )
            with _patched_mark_tied_weights_as_initialized():
                self.model = AutoModel.from_pretrained(
                    model_tag,
                    trust_remote_code=True,
                    low_cpu_mem_usage=False,
                )
        self.model.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            emb = self.model(x)
        return F.normalize(emb, p=2, dim=-1, eps=1e-12)


def build_miewid_model(model_tag: str, device: str) -> torch.nn.Module:
    return MiewIdWrapper(model_tag).to(device)


def build_miewid_transform(
    image_size: int,
    hflip: bool = False,
    vflip: bool = False,
    resize_mode: str = "stretch",
    pad_fill: int = 0,
):
    return build_normalized_rgb_transform(
        image_size=image_size,
        mean=_MIEWID_MEAN,
        std=_MIEWID_STD,
        hflip=hflip,
        vflip=vflip,
        resize_mode=resize_mode,
        pad_fill=pad_fill,
    )
