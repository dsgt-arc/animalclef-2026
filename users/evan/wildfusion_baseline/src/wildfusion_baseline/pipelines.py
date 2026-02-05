import inspect

import timm
import torchvision.transforms as T
from wildlife_tools.features import (
    AlikedExtractor,
    DeepFeatures,
    DiskExtractor,
    SiftExtractor,
    SuperPointExtractor,
)
from wildlife_tools.similarity import (
    CosineSimilarity,
    MatchLightGlue,
    MatchLOFTR,
    SimilarityPipeline,
    WildFusion,
)
from wildlife_tools.similarity.pairwise.collectors import CollectCounts

from .config import CLIP_MEAN, CLIP_STD, DINOV3_MODELS, MEGADESC_MODELS
from .token_pooling import apply_token_pooling
from .transforms import megadescriptor_transform, simple_transform, timm_eval_transform
from .utils import canonical_extractor, device


def build_pipeline(
    extractor_name,
    calibration_obj,
    mu=0.5,
    device_name=None,
    num_workers=32,
    token_source: str | None = "auto",
    token_reduce: str | None = "auto",
    batch_size: int | None = None,
):
    """Factory for SimilarityPipeline objects used by WildFusion."""
    device_name = device_name or device()
    name = canonical_extractor(extractor_name)
    thresholds = (mu,) if isinstance(mu, (float, int)) else tuple(mu)
    batch_override = int(batch_size) if batch_size is not None else None

    def resolve_batch(default: int) -> int:
        if batch_override is None or batch_override <= 0:
            return default
        return batch_override


    # --- Global pipelines ---
    if name in MEGADESC_MODELS:
        cfg = MEGADESC_MODELS[name]
        model = timm.create_model(str(cfg["hf_id"]), num_classes=0, pretrained=True)
        model, _, _ = apply_token_pooling(model, name, token_source, token_reduce)
        extractor = DeepFeatures(
            model,
            device=device_name,
            num_workers=num_workers,
            batch_size=resolve_batch(cfg["batch"]),
        )
        transform = megadescriptor_transform(cfg["img"])
        matcher = CosineSimilarity()
        return SimilarityPipeline(matcher=matcher, extractor=extractor, calibration=calibration_obj, transform=transform)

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
            batch_size=resolve_batch(cfg["batch"]),
        )
        matcher = CosineSimilarity()
        return SimilarityPipeline(matcher=matcher, extractor=extractor, calibration=calibration_obj, transform=transform)

    if name == "dinov2-vits14":
        model = timm.create_model("hf-hub:timm/vit_small_patch14_dinov2.lvd142m", num_classes=0, pretrained=True)
        transform = timm_eval_transform(model)
        model, _, _ = apply_token_pooling(model, name, token_source, token_reduce)
        extractor = DeepFeatures(
            model,
            device=device_name,
            num_workers=num_workers,
            batch_size=resolve_batch(512),
        )
        matcher = CosineSimilarity()
        return SimilarityPipeline(matcher=matcher, extractor=extractor, calibration=calibration_obj, transform=transform)

    if name == "dinov2-vitb14":
        model = timm.create_model("hf-hub:timm/vit_base_patch14_dinov2.lvd142m", num_classes=0, pretrained=True)
        transform = timm_eval_transform(model)
        model, _, _ = apply_token_pooling(model, name, token_source, token_reduce)
        extractor = DeepFeatures(
            model,
            device=device_name,
            num_workers=num_workers,
            batch_size=resolve_batch(256),
        )
        matcher = CosineSimilarity()
        return SimilarityPipeline(matcher=matcher, extractor=extractor, calibration=calibration_obj, transform=transform)

    if name == "dinov2-vitl14":
        model = timm.create_model("hf-hub:timm/vit_large_patch14_dinov2.lvd142m", num_classes=0, pretrained=True)
        transform = timm_eval_transform(model)
        model, _, _ = apply_token_pooling(model, name, token_source, token_reduce)
        extractor = DeepFeatures(
            model,
            device=device_name,
            num_workers=num_workers,
            batch_size=resolve_batch(128),
        )
        matcher = CosineSimilarity()
        return SimilarityPipeline(matcher=matcher, extractor=extractor, calibration=calibration_obj, transform=transform)

    if name == "dinov2-vits14-reg4":
        model = timm.create_model(
            "hf-hub:timm/vit_small_patch14_reg4_dinov2.lvd142m",
            num_classes=0,
            pretrained=True,
        )
        transform = timm_eval_transform(model)
        model, _, _ = apply_token_pooling(model, name, token_source, token_reduce)
        extractor = DeepFeatures(
            model,
            device=device_name,
            num_workers=num_workers,
            batch_size=resolve_batch(512),
        )
        matcher = CosineSimilarity()
        return SimilarityPipeline(matcher=matcher, extractor=extractor, calibration=calibration_obj, transform=transform)

    if name == "dinov2-vitb14-reg4":
        model = timm.create_model(
            "hf-hub:timm/vit_base_patch14_reg4_dinov2.lvd142m",
            num_classes=0,
            pretrained=True,
        )
        transform = timm_eval_transform(model)
        model, _, _ = apply_token_pooling(model, name, token_source, token_reduce)
        extractor = DeepFeatures(
            model,
            device=device_name,
            num_workers=num_workers,
            batch_size=resolve_batch(256),
        )
        matcher = CosineSimilarity()
        return SimilarityPipeline(matcher=matcher, extractor=extractor, calibration=calibration_obj, transform=transform)

    if name == "dinov2-vitl14-reg4":
        model = timm.create_model(
            "hf-hub:timm/vit_large_patch14_reg4_dinov2.lvd142m",
            num_classes=0,
            pretrained=True,
        )
        transform = timm_eval_transform(model)
        model, _, _ = apply_token_pooling(model, name, token_source, token_reduce)
        extractor = DeepFeatures(
            model,
            device=device_name,
            num_workers=num_workers,
            batch_size=resolve_batch(128),
        )
        matcher = CosineSimilarity()
        return SimilarityPipeline(matcher=matcher, extractor=extractor, calibration=calibration_obj, transform=transform)

    if name == "clip-vit-b-32":
        model = timm.create_model("hf-hub:timm/vit_base_patch32_clip_224.openai", num_classes=0, pretrained=True)
        model, _, _ = apply_token_pooling(model, name, token_source, token_reduce)
        extractor = DeepFeatures(
            model,
            device=device_name,
            num_workers=num_workers,
            batch_size=resolve_batch(512),
        )
        transform = simple_transform(224, CLIP_MEAN, CLIP_STD)
        matcher = CosineSimilarity()
        return SimilarityPipeline(matcher=matcher, extractor=extractor, calibration=calibration_obj, transform=transform)

    # --- Local pipelines ---
    if name == "superpoint-lightglue":
        extractor = SuperPointExtractor(
            device=device_name,
            num_workers=num_workers,
            max_num_keypoints=512,
            force_num_keypoints=True,
            detection_threshold=0.0,
        )
        transform = T.Compose([T.Resize(size=(512, 512)), T.ToTensor()])
        matcher = MatchLightGlue(
            features="superpoint",
            device=device_name,
            batch_size=resolve_batch(256),
            init_threshold=0.0,
            collector=CollectCounts(thresholds=thresholds),
        )
        return SimilarityPipeline(matcher=matcher, extractor=extractor, calibration=calibration_obj, transform=transform)

    if name == "sift-lightglue":
        extractor = SiftExtractor(max_num_keypoints=512, force_num_keypoints=True, detection_threshold=0.0)
        transform = T.Compose([T.Resize(size=(512, 512)), T.ToTensor()])
        matcher = MatchLightGlue(
            features="sift",
            device=device_name,
            batch_size=resolve_batch(256),
            init_threshold=0.0,
            collector=CollectCounts(thresholds=thresholds),
        )
        return SimilarityPipeline(matcher=matcher, extractor=extractor, calibration=calibration_obj, transform=transform)

    if name == "aliked-lightglue":
        extractor = AlikedExtractor(
            device=device_name,
            num_workers=num_workers,
            max_num_keypoints=512,
            force_num_keypoints=True,
            detection_threshold=0.0,
        )
        transform = T.Compose([T.Resize(size=(512, 512)), T.ToTensor()])
        matcher = MatchLightGlue(
            features="aliked",
            device=device_name,
            batch_size=resolve_batch(256),
            init_threshold=0.0,
            collector=CollectCounts(thresholds=thresholds),
        )
        return SimilarityPipeline(matcher=matcher, extractor=extractor, calibration=calibration_obj, transform=transform)

    if name == "disk-lightglue":
        extractor = DiskExtractor(
            device=device_name,
            num_workers=num_workers,
            max_num_keypoints=512,
            force_num_keypoints=True,
            detection_threshold=0.0,
        )
        transform = T.Compose([T.Resize(size=(512, 512)), T.ToTensor()])
        matcher = MatchLightGlue(
            features="disk",
            device=device_name,
            batch_size=resolve_batch(256),
            init_threshold=0.0,
            collector=CollectCounts(thresholds=thresholds),
        )
        return SimilarityPipeline(matcher=matcher, extractor=extractor, calibration=calibration_obj, transform=transform)

    if name == "loftr":
        extractor = None
        transform = T.Compose([T.Resize(size=(512, 512)), T.Grayscale(), T.ToTensor()])
        matcher = MatchLOFTR(
            pretrained="outdoor",
            device=device_name,
            init_threshold=0.0,
            batch_size=resolve_batch(128),
            collector=CollectCounts(thresholds=thresholds),
        )
        return SimilarityPipeline(matcher=matcher, extractor=extractor, calibration=calibration_obj, transform=transform)

    raise ValueError(f"Unknown pipeline extractor_name: {extractor_name} (canonical: {name})")


def make_wildfusion(calibrated_pipelines_list, priority_pipeline):
    """
    Compatibility helper: wildlife-tools has used different argument names over versions.
    Supports both:
      - WildFusion(calibrated_matchers=..., priority_matcher=...)
      - WildFusion(calibrated_pipelines=..., priority_pipeline=...)
    """
    sig = inspect.signature(WildFusion.__init__)
    params = set(sig.parameters.keys())

    kwargs = {}
    if "calibrated_matchers" in params:
        kwargs["calibrated_matchers"] = calibrated_pipelines_list
    elif "calibrated_pipelines" in params:
        kwargs["calibrated_pipelines"] = calibrated_pipelines_list
    else:
        # best-effort fallback (positional)
        return WildFusion(calibrated_pipelines_list)

    if priority_pipeline is not None:
        if "priority_matcher" in params:
            kwargs["priority_matcher"] = priority_pipeline
        elif "priority_pipeline" in params:
            kwargs["priority_pipeline"] = priority_pipeline
        # else: no priority arg supported in this version

    return WildFusion(**kwargs)
