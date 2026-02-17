"""Extractor and matcher builder functions for the WildFusion pipeline."""

import timm
import torchvision.transforms as T
from wildlife_tools.features import (
    DeepFeatures,
    SuperPointExtractor,
    DiskExtractor,
    AlikedExtractor,
    SiftExtractor,
)
from wildlife_tools.similarity import (
    CosineSimilarity,
    SimilarityPipeline,
    MatchLightGlue,
    CollectCounts,
)

# Extractor registry: name -> (class, LightGlue features_key) for local matchers.
# MegaDescriptor is handled separately as the global extractor.
LOCAL_EXTRACTORS = {
    "superpoint": (SuperPointExtractor, "superpoint"),
    "disk": (DiskExtractor, "disk"),
    "aliked": (AlikedExtractor, "aliked"),
    "sift": (SiftExtractor, "sift"),
}


def build_extractor(name, device="cuda"):
    """Build extractor and transform for a given extractor name."""
    if name == "megadescriptor":
        model = timm.create_model(
            "hf-hub:BVRA/MegaDescriptor-L-384", num_classes=0, pretrained=True
        )
        extractor = DeepFeatures(model, device=device, batch_size=256)
        transform = T.Compose(
            [
                T.Resize((384, 384)),
                T.ToTensor(),
                T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ]
        )
    elif name in LOCAL_EXTRACTORS:
        cls, _ = LOCAL_EXTRACTORS[name]
        extractor = cls(
            max_num_keypoints=512,
            force_num_keypoints=True,
            detection_threshold=0.0,
        )
        transform = T.Compose([T.Resize((512, 512)), T.ToTensor()])
    else:
        raise ValueError(f"Unknown extractor: {name}")
    return extractor, transform


def build_matcher(name, device="cuda"):
    """Build matcher for a given extractor name."""
    if name == "megadescriptor":
        return CosineSimilarity()
    elif name in LOCAL_EXTRACTORS:
        _, features_key = LOCAL_EXTRACTORS[name]
        return MatchLightGlue(
            features=features_key,
            device=device,
            batch_size=256,
            init_threshold=0.0,
            collector=CollectCounts(thresholds=(0.5,)),
        )
    else:
        raise ValueError(f"Unknown matcher: {name}")


def build_pipeline(name, with_extractor=True, calibration=None, device="cuda"):
    """Build a SimilarityPipeline for a given extractor name.

    When with_extractor=False the pipeline expects pre-extracted FeatureDataset
    inputs — SimilarityPipeline.get_feature_dataset() returns them as-is.
    """
    matcher = build_matcher(name, device=device)
    if with_extractor:
        extractor, transform = build_extractor(name, device=device)
    else:
        extractor = None
        transform = None
    return SimilarityPipeline(matcher, extractor, calibration, transform)
