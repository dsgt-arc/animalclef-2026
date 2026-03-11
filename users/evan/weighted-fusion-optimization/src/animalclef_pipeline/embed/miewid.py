from __future__ import annotations

import warnings

import torch
import torch.nn.functional as F

from .base import build_normalized_rgb_transform

MIEWID_DEFAULT_NAME = "miewid-msv3"
MIEWID_ALIASES = ("miewid", "miewid-msv3", "miew")
_MIEWID_MEAN = (0.485, 0.456, 0.406)
_MIEWID_STD = (0.229, 0.224, 0.225)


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

            import transformers.modeling_utils as modeling_utils

            original = modeling_utils.PreTrainedModel._adjust_tied_keys_with_tied_pointers

            def _patched(self_model, missing_and_mismatched):
                tied_attr = getattr(self_model, "all_tied_weights_keys", None)
                if isinstance(tied_attr, set):
                    self_model.all_tied_weights_keys = {k: None for k in tied_attr}
                elif tied_attr is None:
                    fallback = getattr(self_model, "_tied_weights_keys", None)
                    if isinstance(fallback, dict):
                        self_model.all_tied_weights_keys = dict(fallback)
                    elif fallback is None:
                        self_model.all_tied_weights_keys = {}
                    else:
                        self_model.all_tied_weights_keys = {k: None for k in fallback}

                out = original(self_model, missing_and_mismatched)
                tied_attr = getattr(self_model, "all_tied_weights_keys", None)
                if isinstance(tied_attr, set):
                    self_model.all_tied_weights_keys = {k: None for k in tied_attr}
                return out

            modeling_utils.PreTrainedModel._adjust_tied_keys_with_tied_pointers = _patched
            try:
                warnings.warn(
                    "Applied compatibility patch for miewid-msv3 remote model with current transformers version.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self.model = AutoModel.from_pretrained(
                    model_tag,
                    trust_remote_code=True,
                    low_cpu_mem_usage=False,
                )
            finally:
                modeling_utils.PreTrainedModel._adjust_tied_keys_with_tied_pointers = original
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
