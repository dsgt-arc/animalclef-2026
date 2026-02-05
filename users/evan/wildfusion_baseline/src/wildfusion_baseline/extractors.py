from typing import Tuple

import timm
import torch
import torchvision.transforms as T
from wildlife_tools.features import (
    AlikedExtractor,
    DeepFeatures,
    DiskExtractor,
    SiftExtractor,
    SuperPointExtractor,
)

from .config import CLIP_MEAN, CLIP_STD, DINOV3_MODELS, MEGADESC_MODELS
from .token_pooling import apply_token_pooling, validate_token_pooling_for_extractor
from .transforms import megadescriptor_transform, simple_transform, timm_eval_transform
from .utils import canonical_extractor, device


def build_extractor_and_transform(
    extractor_name: str,
    num_workers: int,
    device_name: str | None = None,
    token_source: str | None = "auto",
    token_reduce: str | None = "auto",
) -> Tuple[object, T.Compose]:
    device_name = device_name or device()
    name = canonical_extractor(extractor_name)

    validate_token_pooling_for_extractor(name, token_source, token_reduce)

    # --- MegaDescriptor family (paper-aligned preprocessing) ---
    if name in MEGADESC_MODELS:
        cfg = MEGADESC_MODELS[name]
        model = timm.create_model(str(cfg["hf_id"]), num_classes=0, pretrained=True)
        model, _, _ = apply_token_pooling(model, name, token_source, token_reduce)
        extractor = DeepFeatures(
            model,
            device=device_name,
            num_workers=num_workers,
            batch_size=cfg["batch"],
        )
        transform = megadescriptor_transform(cfg["img"])
        return extractor, transform

    # --- DINOv3 (requires timm >= 1.0.20) ---
    if name in DINOV3_MODELS:
        cfg = DINOV3_MODELS[name]
        model = timm.create_model(
            str(cfg["timm_name"]),
            num_classes=0,
            pretrained=True,
        )
        transform = timm_eval_transform(model)
        model, _, _ = apply_token_pooling(model, name, token_source, token_reduce)
        extractor = DeepFeatures(
            model,
            device=device_name,
            num_workers=num_workers,
            batch_size=cfg["batch"],
        )
        return extractor, transform

    # --- DINOv2 ---
    if name == "dinov2-vits14":
        model = timm.create_model(
            "hf-hub:timm/vit_small_patch14_dinov2.lvd142m",
            num_classes=0,
            pretrained=True,
        )
        transform = timm_eval_transform(model)
        model, _, _ = apply_token_pooling(model, name, token_source, token_reduce)
        extractor = DeepFeatures(model, device=device_name, num_workers=num_workers, batch_size=512)
        return extractor, transform

    if name == "dinov2-vitb14":
        model = timm.create_model(
            "hf-hub:timm/vit_base_patch14_dinov2.lvd142m",
            num_classes=0,
            pretrained=True,
        )
        transform = timm_eval_transform(model)
        model, _, _ = apply_token_pooling(model, name, token_source, token_reduce)
        extractor = DeepFeatures(model, device=device_name, num_workers=num_workers, batch_size=256)
        return extractor, transform

    if name == "dinov2-vitl14":
        model = timm.create_model(
            "hf-hub:timm/vit_large_patch14_dinov2.lvd142m",
            num_classes=0,
            pretrained=True,
        )
        transform = timm_eval_transform(model)
        model, _, _ = apply_token_pooling(model, name, token_source, token_reduce)
        extractor = DeepFeatures(model, device=device_name, num_workers=num_workers, batch_size=128)
        return extractor, transform

    if name == "dinov2-vits14-reg4":
        model = timm.create_model(
            "hf-hub:timm/vit_small_patch14_reg4_dinov2.lvd142m",
            num_classes=0,
            pretrained=True,
        )
        transform = timm_eval_transform(model)
        model, _, _ = apply_token_pooling(model, name, token_source, token_reduce)
        extractor = DeepFeatures(model, device=device_name, num_workers=num_workers, batch_size=512)
        return extractor, transform

    if name == "dinov2-vitb14-reg4":
        model = timm.create_model(
            "hf-hub:timm/vit_base_patch14_reg4_dinov2.lvd142m",
            num_classes=0,
            pretrained=True,
        )
        transform = timm_eval_transform(model)
        model, _, _ = apply_token_pooling(model, name, token_source, token_reduce)
        extractor = DeepFeatures(model, device=device_name, num_workers=num_workers, batch_size=256)
        return extractor, transform

    if name == "dinov2-vitl14-reg4":
        model = timm.create_model(
            "hf-hub:timm/vit_large_patch14_reg4_dinov2.lvd142m",
            num_classes=0,
            pretrained=True,
        )
        transform = timm_eval_transform(model)
        model, _, _ = apply_token_pooling(model, name, token_source, token_reduce)
        extractor = DeepFeatures(model, device=device_name, num_workers=num_workers, batch_size=128)
        return extractor, transform

    # --- CLIP ---
    if name == "clip-vit-b-32":
        model = timm.create_model(
            "hf-hub:timm/vit_base_patch32_clip_224.openai",
            num_classes=0,
            pretrained=True,
        )
        model, _, _ = apply_token_pooling(model, name, token_source, token_reduce)
        extractor = DeepFeatures(model, device=device_name, num_workers=num_workers, batch_size=512)
        # IMPORTANT: CLIP normalization != ImageNet
        transform = simple_transform(224, CLIP_MEAN, CLIP_STD)
        return extractor, transform

    # --- Local extractors ---
    if name == "superpoint":
        extractor = SuperPointExtractor(
            device=device_name,
            num_workers=num_workers,
            max_num_keypoints=512,
            force_num_keypoints=True,
            detection_threshold=0.0,
        )
        transform = T.Compose([T.Resize(size=(512, 512)), T.ToTensor()])
        return extractor, transform

    if name == "disk":
        extractor = DiskExtractor(
            device=device_name,
            num_workers=num_workers,
            max_num_keypoints=512,
            force_num_keypoints=True,
            detection_threshold=0.0,
        )
        transform = T.Compose([T.Resize(size=(512, 512)), T.ToTensor()])
        return extractor, transform

    if name == "aliked":
        extractor = AlikedExtractor(
            device=device_name,
            num_workers=num_workers,
            max_num_keypoints=512,
            force_num_keypoints=True,
            detection_threshold=0.0,
        )
        transform = T.Compose([T.Resize(size=(512, 512)), T.ToTensor()])
        return extractor, transform

    if name == "sift":
        extractor = SiftExtractor(
            max_num_keypoints=512,
            force_num_keypoints=True,
            detection_threshold=0.0,
        )
        transform = T.Compose([T.Resize(size=(512, 512)), T.ToTensor()])
        return extractor, transform

    raise ValueError(f"Unknown extractor_name: {extractor_name} (canonical: {name})")
