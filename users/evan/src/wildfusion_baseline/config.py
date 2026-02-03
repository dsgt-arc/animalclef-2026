from typing import Dict, List, Tuple, TypedDict

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# CLIP mean/std (OpenAI CLIP)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

MEGA_MEAN = (0.5, 0.5, 0.5)
MEGA_STD = (0.5, 0.5, 0.5)


class MegaDescConfig(TypedDict):
    hf_id: str
    img: int
    mean: Tuple[float, float, float]
    std: Tuple[float, float, float]
    batch: int


class DinoV3Config(TypedDict):
    timm_name: str
    batch: int

# Smaller MegaDescriptor variants for GPU-constrained machines
MEGADESC_MODELS: Dict[str, MegaDescConfig] = {
    # Large
    "megadescriptor-l-384": {
        "hf_id": "hf-hub:BVRA/MegaDescriptor-L-384",
        "img": 384,
        "mean": MEGA_MEAN,
        "std": MEGA_STD,
        "batch": 256,
    },
    "megadescriptor-l-224": {
        "hf_id": "hf-hub:BVRA/MegaDescriptor-L-224",
        "img": 224,
        "mean": MEGA_MEAN,
        "std": MEGA_STD,
        "batch": 512,
    },
    # Medium-ish
    "megadescriptor-b-224": {
        "hf_id": "hf-hub:BVRA/MegaDescriptor-B-224",
        "img": 224,
        "mean": MEGA_MEAN,
        "std": MEGA_STD,
        "batch": 512,
    },
    "megadescriptor-s-224": {
        "hf_id": "hf-hub:BVRA/MegaDescriptor-S-224",
        "img": 224,
        "mean": MEGA_MEAN,
        "std": MEGA_STD,
        "batch": 512,
    },
    "megadescriptor-t-224": {
        "hf_id": "hf-hub:BVRA/MegaDescriptor-T-224",
        "img": 224,
        "mean": MEGA_MEAN,
        "std": MEGA_STD,
        "batch": 512,
    },
}

MEGADESC_ALIASES = {
    "megadescriptor-l": "megadescriptor-l-384",
    "megadescriptor-t": "megadescriptor-t-224",
    "megadescriptor-s": "megadescriptor-s-224",
    "megadescriptor-b": "megadescriptor-b-224",
}

DINOV2_EXTRACTORS: List[str] = [
    "dinov2-vits14",
    "dinov2-vitb14",
    "dinov2-vitl14",
]

DINOV2_REG4_EXTRACTORS: List[str] = [
    "dinov2-vits14-reg4",
    "dinov2-vitb14-reg4",
    "dinov2-vitl14-reg4",
]

# DINOv3 models (requires timm >= 1.0.20)
# Model cards: https://huggingface.co/timm/vit_*_dinov3.lvd1689m
DINOV3_MODELS: Dict[str, DinoV3Config] = {
    "dinov3-vits16": {
        "timm_name": "vit_small_patch16_dinov3.lvd1689m",
        "batch": 512,
    },
    "dinov3-vitb16": {
        "timm_name": "vit_base_patch16_dinov3.lvd1689m",
        "batch": 256,
    },
    "dinov3-vith16plus": {
        "timm_name": "vit_huge_plus_patch16_dinov3.lvd1689m",
        "batch": 16,
    },
    "dinov3-vit7b16": {
        "timm_name": "vit_7b_patch16_dinov3.lvd1689m",
        "batch": 1,
    },
}

DINOV3_ALIASES = {
    "dinov3-small": "dinov3-vits16",
    "dinov3-s": "dinov3-vits16",
    "dinov3-b": "dinov3-vitb16",
    "dinov3-base": "dinov3-vitb16",
    "dinov3-h+": "dinov3-vith16plus",
    "dinov3-hplus": "dinov3-vith16plus",
    "dinov3-huge": "dinov3-vith16plus",
    "dinov3-7b": "dinov3-vit7b16",
}

GLOBAL_EXTRACTORS: List[str] = [
    # MegaDescriptor family
    "megadescriptor-l-384",
    "megadescriptor-l-224",
    "megadescriptor-b-224",
    "megadescriptor-s-224",
    "megadescriptor-t-224",
    # DINOv2
    *DINOV2_EXTRACTORS,
    *DINOV2_REG4_EXTRACTORS,
    # DINOv3
    "dinov3-vits16",
    "dinov3-vitb16",
    "dinov3-vith16plus",
    "dinov3-vit7b16",
    # CLIP
    "clip-vit-b-32",
]

LOCAL_EXTRACTORS: List[str] = ["superpoint", "disk", "aliked", "sift"]

GLOBAL_SIMILARITIES: List[str] = ["cosine"]
LOCAL_SIMILARITIES: List[str] = ["lightglue"]
