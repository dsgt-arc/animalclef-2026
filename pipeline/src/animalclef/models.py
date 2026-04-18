"""Global-feature model registry (MiewID, MegaDescriptor) with instance cache.

Role
----
Single place backbones are instantiated. ``get_model`` memoises on
``model_type`` so re-use across species (e.g. MiewID for both lynx and
salamander) doesn't reload weights. Cache is **process-local** — Luigi with
``--workers > 1`` spawns new workers and loses the cache, so the smoke
template runs with ``--workers 1``.

Structure
---------
::

    get_model(model_type, device)
        │
        ├──► MiewIDWrapper         (conservationxlabs/miewid-msv3, HF)
        ├──► MegaDescriptorWrapper (BVRA/MegaDescriptor-L-384, timm+HF)
        │
        ▼
    _MODEL_CACHE[model_type]
        │
        ▼
    returned to tasks/features.py::extract_global_features

    get_global_transform(model_type, image_size)
        │
        ▼
    SquarePad -> Resize -> ToTensor -> Normalize(MODEL_PREPROCESS[type])

Adding a backbone
-----------------
1. Add a ``<Name>Wrapper(nn.Module)`` class here.
2. Register it in :func:`get_model` (branch on ``model_type``).
3. Add normalisation stats to :data:`MODEL_PREPROCESS`.
4. Add the string to ``BACKBONE_NAMES`` in ``tasks/base.py``.
5. Reference the backbone in ``species_config.yaml`` via ``model_type``.

Ported from ``users/evan/clef-winner/animalclef-2026-pipeline.py``.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torchvision.transforms as T

from .data import SquarePad


# Normalization stats per backbone.
# miewid: ImageNet statistics (from conservationxlabs/miewid-msv3 HuggingFace card).
# megadescriptor: [-1, 1] range (from timm model config for BVRA/MegaDescriptor-L-384).
MODEL_PREPROCESS: Dict[str, Dict[str, tuple]] = {
    "miewid": {
        "mean": (0.485, 0.456, 0.406),
        "std": (0.229, 0.224, 0.225),
    },
    "megadescriptor": {
        "mean": (0.5, 0.5, 0.5),
        "std": (0.5, 0.5, 0.5),
    },
}


def patch_transformers_remote_model_compat() -> None:
    """Add ``all_tied_weights_keys`` to ``PreTrainedModel`` for older MiewID checkpoints."""
    from transformers.modeling_utils import PreTrainedModel

    if not hasattr(PreTrainedModel, "all_tied_weights_keys"):

        @property
        def all_tied_weights_keys(self):
            keys = getattr(self, "_tied_weights_keys", None) or []
            return {k: k for k in keys}

        PreTrainedModel.all_tied_weights_keys = all_tied_weights_keys


class MiewIDWrapper(nn.Module):
    """MiewID-MSV3 backbone; loaded from HuggingFace with trust_remote_code."""

    def __init__(self):
        super().__init__()
        from transformers import AutoModel

        patch_transformers_remote_model_compat()
        self.backbone = AutoModel.from_pretrained(
            "conservationxlabs/miewid-msv3",
            trust_remote_code=True,
            revision="main",
            code_revision="main",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class MegaDescriptorWrapper(nn.Module):
    """MegaDescriptor-L-384 backbone; loaded via timm/HF hub."""

    def __init__(self):
        super().__init__()
        import timm

        self.backbone = timm.create_model(
            "hf-hub:BVRA/MegaDescriptor-L-384",
            pretrained=True,
        )
        self.backbone.reset_classifier(0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


_MODEL_CACHE: Dict[str, nn.Module] = {}


def _pick_device(device: torch.device | None) -> torch.device:
    if device is not None:
        return device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_model(
    model_type: str,
    device: torch.device | None = None,
    *,
    use_channels_last: bool | None = None,
) -> nn.Module:
    """Load ``model_type`` once and cache it.

    Re-use across species is a non-trivial speedup in Evan's pipeline (MiewID
    for both lynx and salamander, for example). The cache is process-local.
    """
    if model_type in _MODEL_CACHE:
        return _MODEL_CACHE[model_type]

    if model_type == "miewid":
        model = MiewIDWrapper()
    elif model_type == "megadescriptor":
        model = MegaDescriptorWrapper()
    else:
        raise ValueError(f"Unknown model_type={model_type}")

    device = _pick_device(device)
    model = model.to(device)

    if use_channels_last is None:
        use_channels_last = device.type == "cuda"
    if use_channels_last:
        try:
            model = model.to(memory_format=torch.channels_last)
        except Exception:
            pass

    model.eval()
    _MODEL_CACHE[model_type] = model
    return model


def clear_model_cache() -> None:
    """Drop cached backbones (useful between species during low-memory runs)."""
    _MODEL_CACHE.clear()


def get_global_transform(model_type: str, image_size: int) -> T.Compose:
    """Per-backbone preprocessing: SquarePad -> Resize -> ToTensor -> Normalize."""
    prep = MODEL_PREPROCESS[model_type]
    return T.Compose(
        [
            SquarePad(),
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(mean=prep["mean"], std=prep["std"]),
        ]
    )
