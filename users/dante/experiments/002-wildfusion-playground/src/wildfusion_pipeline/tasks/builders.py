"""Extractor + matcher builder functions for WildFusion playground"""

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

# set device
device = "cuda"

# Extractor registry: name -> (class, LightGlue features_key, Image Size, Should Normalize)
EXTRACTOR_REGISTRY = {
    # local extractors
    "superpoint": (SuperPointExtractor, "superpoint", 512, False),
    "disk": (DiskExtractor, "disk", 512, False),
    "aliked": (AlikedExtractor, "aliked", 512, False),
    "sift": (SiftExtractor, "sift", 512, False),
    # global extractors
    "megadescriptor": (None, None, 384, True),
}

def _get_transform(size: int, normalize: bool):
    """Helper to build standard vision transforms"""
    layers = [T.Resize((size, size)), T.ToTensor()]
    if normalize:
        layers.append(T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)))
    return T.Compose(layers)

def build_extractor(name, device=device):
    """Build extractor and transform for given extractor name"""
    if name not in EXTRACTOR_REGISTRY:
        raise ValueError(f"Unknown extractor: {name}")

    cls, _, size, normalize = EXTRACTOR_REGISTRY[name]
    transform = _get_transform(size, normalize)

    if name == "megadescriptor":
        model = timm.create_model("hf-hub:BVRA/MegaDescriptor-L-384", num_classes=0, pretrained=True)
        return DeepFeatures(model, device=device, batch_size=32), transform

    extractor = cls(max_num_keypoints=512, force_num_keypoints=True, detection_threshold=0.0)
    return extractor, transform

def build_matcher(name, device=device):
    """Build matcher for given extractor name"""
    if name == "megadescriptor":
        return CosineSimilarity()
    
    if name in EXTRACTOR_REGISTRY:
        _, key, _, _ = EXTRACTOR_REGISTRY[name]
        return MatchLightGlue(
            features=key, device=device, batch_size=256,
            init_threshold=0.0, collector=CollectCounts(thresholds=(0.5,))
        )
    
    raise ValueError(f"Unknown matcher: {name}")

def build_pipeline(name, with_extractor=True, calibration=None, device=device):
    """
    Build Similarity Pipeline for given extractor name
    
    When with_extractor=False, pipeline expects pre-extracted FeatureDataset
    inputs - SimilarityPipeline.get_feature_dataset() returns them as-is
    """
    extractor, transform = build_extractor(name, device) if with_extractor else (None, None)
    matcher = build_matcher(name, device)
    return SimilarityPipeline(matcher, extractor, calibration, transform)