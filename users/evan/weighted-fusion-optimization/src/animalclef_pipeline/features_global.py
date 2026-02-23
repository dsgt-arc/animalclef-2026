from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T

from .config import GlobalConfig
from .data import make_image_dataset
from .preprocess import compose_image_transforms
from .utils import cosine_to_01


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
        return F.normalize(emb, p=2, dim=-1)


@dataclass
class GlobalPipeline:
    name: str
    image_size: int
    base_transform: object
    pipeline: object


def _build_miew_pipelines(cfg: GlobalConfig, device: str) -> list[GlobalPipeline]:
    from wildlife_tools.features import DeepFeatures
    from wildlife_tools.similarity import CosineSimilarity, SimilarityPipeline

    model = MiewIdWrapper(cfg.miew_model_tag).to(device)
    img_size = cfg.miew_image_size
    base_transform = T.Compose(
        [
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    extractor = DeepFeatures(
        model=model,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        device=device,
    )
    base_pipe = SimilarityPipeline(
        extractor=extractor,
        matcher=CosineSimilarity(),
        calibration=None,
        transform=base_transform,
    )

    out = [GlobalPipeline(name="miewid-msv3", image_size=img_size, base_transform=base_transform, pipeline=base_pipe)]

    if cfg.tta_hflip:
        hflip_transform = T.Compose(
            [
                T.Resize((img_size, img_size)),
                T.RandomHorizontalFlip(p=1.0),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        hflip_pipe = SimilarityPipeline(
            extractor=extractor,
            matcher=CosineSimilarity(),
            calibration=None,
            transform=hflip_transform,
        )
        out.append(
            GlobalPipeline(
                name="miewid-msv3-hflip",
                image_size=img_size,
                base_transform=hflip_transform,
                pipeline=hflip_pipe,
            )
        )

    return out


def _build_mega_pipelines(cfg: GlobalConfig, device: str) -> list[GlobalPipeline]:
    import timm
    from wildlife_tools.features import DeepFeatures
    from wildlife_tools.similarity import CosineSimilarity, SimilarityPipeline

    model = timm.create_model(cfg.mega_model_name, pretrained=True)
    if hasattr(model, "reset_classifier"):
        model.reset_classifier(0)
    model = model.eval().to(device)
    img_size = cfg.mega_image_size
    base_transform = T.Compose(
        [
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ]
    )
    extractor = DeepFeatures(
        model=model,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        device=device,
    )
    base_pipe = SimilarityPipeline(
        extractor=extractor,
        matcher=CosineSimilarity(),
        calibration=None,
        transform=base_transform,
    )

    out = [
        GlobalPipeline(
            name="megadescriptor-l-384",
            image_size=img_size,
            base_transform=base_transform,
            pipeline=base_pipe,
        )
    ]

    if cfg.tta_hflip:
        hflip_transform = T.Compose(
            [
                T.Resize((img_size, img_size)),
                T.RandomHorizontalFlip(p=1.0),
                T.ToTensor(),
                T.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
            ]
        )
        hflip_pipe = SimilarityPipeline(
            extractor=extractor,
            matcher=CosineSimilarity(),
            calibration=None,
            transform=hflip_transform,
        )
        out.append(
            GlobalPipeline(
                name="megadescriptor-l-384-hflip",
                image_size=img_size,
                base_transform=hflip_transform,
                pipeline=hflip_pipe,
            )
        )

    return out


def build_global_pipelines(cfg: GlobalConfig, device: str) -> list[GlobalPipeline]:
    out: list[GlobalPipeline] = []

    model_key = cfg.primary_model.lower().strip()
    if model_key in {"miewid", "miewid-msv3", "miew"}:
        out.extend(_build_miew_pipelines(cfg, device=device))
    elif model_key in {"megadescriptor", "megadescriptor-l-384", "mega"}:
        out.extend(_build_mega_pipelines(cfg, device=device))
    else:
        raise ValueError(f"Unsupported global primary_model: {cfg.primary_model}")

    if cfg.secondary_model:
        sec_key = cfg.secondary_model.lower().strip()
        has_miew = any(p.name.startswith("miewid-msv3") for p in out)
        has_mega = any(p.name.startswith("megadescriptor-l-384") for p in out)
        if sec_key in {"miewid", "miewid-msv3", "miew"} and not has_miew:
            out.extend(_build_miew_pipelines(cfg, device=device))
        elif sec_key in {"megadescriptor", "megadescriptor-l-384", "mega"} and not has_mega:
            out.extend(_build_mega_pipelines(cfg, device=device))

    return out


def compute_global_similarity(
    meta_df,
    root: str,
    pipes: list[GlobalPipeline],
    weights: list[float] | None = None,
    pre_transform: object | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    if not pipes:
        raise ValueError("At least one global pipeline is required")

    if weights is None:
        weights = [1.0 / len(pipes)] * len(pipes)

    per_model: dict[str, np.ndarray] = {}
    fused: np.ndarray | None = None
    ds = make_image_dataset(meta_df, root=root, transform=None, load_label=True)

    for w, p in zip(weights, pipes, strict=True):
        p.pipeline.transform = compose_image_transforms(pre_transform, p.base_transform)
        cos = p.pipeline(ds, ds)
        sim01 = cosine_to_01(np.asarray(cos, dtype=np.float32))
        per_model[p.name] = sim01
        if fused is None:
            fused = w * sim01
        else:
            fused += w * sim01

    if fused is None:
        raise RuntimeError("Failed to compute global similarity")

    return fused.astype(np.float32), per_model
