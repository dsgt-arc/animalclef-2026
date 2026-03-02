"""Single-image keypoint extraction using wildlife-tools extractors."""

import torch
import torchvision.transforms as T
from PIL import Image
from wildlife_tools.features import SuperPointExtractor, AlikedExtractor, SiftExtractor

EXTRACTORS = {
    "superpoint": (SuperPointExtractor, "superpoint"),
    "aliked": (AlikedExtractor, "aliked"),
    "sift": (SiftExtractor, "sift"),
}

# Shared transform: resize to 512x512 and convert to tensor (RGB [0,1])
TRANSFORM = T.Compose([T.Resize((512, 512)), T.ToTensor()])


def build_extractor(extractor_name: str, device: str = "cpu"):
    """Instantiate an extractor by name."""
    if extractor_name not in EXTRACTORS:
        raise ValueError(
            f"Unknown extractor: {extractor_name}. Choose from {list(EXTRACTORS)}"
        )
    cls, _ = EXTRACTORS[extractor_name]
    return cls(
        max_num_keypoints=512,
        force_num_keypoints=True,
        detection_threshold=0.0,
        device=device,
    )


def extract_keypoints(
    image: Image.Image,
    extractor_name: str,
    device: str = "cpu",
    extractor=None,
) -> dict:
    """Extract keypoints from a single PIL image.

    Args:
        image: PIL image to extract keypoints from.
        extractor_name: Name of the extractor (superpoint, aliked, sift).
        device: Device for inference.
        extractor: Pre-built extractor instance. If provided, avoids
            rebuilding the model on every call.

    Returns a dict with:
        keypoints: (N, 2) float array of (x, y) coordinates
        keypoint_scores: (N,) float array of scores
        image_size: (H, W) of the input tensor
        num_keypoints: number of non-padded keypoints
    """
    if extractor is None:
        extractor = build_extractor(extractor_name, device=device)

    tensor = TRANSFORM(image).unsqueeze(0).to(device)  # [1, 3, H, W]

    extractor.model.to(device)
    with torch.inference_mode():
        output = extractor.model({"image": tensor})
        output = {k: v.squeeze(0).cpu() for k, v in output.items()}
        output["image_size"] = torch.tensor(tensor.shape[2:])

    keypoints = output["keypoints"]  # [N, 2]
    scores = output["keypoint_scores"]  # [N]

    # Filter zero-score padded keypoints
    valid = scores > 0
    keypoints = keypoints[valid]
    scores = scores[valid]

    return {
        "keypoints": keypoints.numpy(),
        "keypoint_scores": scores.numpy(),
        "image_size": tuple(output["image_size"].tolist()),
        "num_keypoints": int(valid.sum()),
    }


def keypoints_to_json(image_id: str, extractor_name: str, result: dict) -> dict:
    """Convert extraction result to JSON-serializable dict."""
    scores = result["keypoint_scores"]
    return {
        "image_id": image_id,
        "extractor": extractor_name,
        "image_size": list(result["image_size"]),
        "num_keypoints": result["num_keypoints"],
        "keypoints": [
            {"x": float(kp[0]), "y": float(kp[1]), "score": float(s)}
            for kp, s in zip(result["keypoints"], scores)
        ],
        "score_stats": {
            "min": float(scores.min()) if len(scores) > 0 else 0.0,
            "max": float(scores.max()) if len(scores) > 0 else 0.0,
            "mean": float(scores.mean()) if len(scores) > 0 else 0.0,
            "std": float(scores.std()) if len(scores) > 0 else 0.0,
        },
    }
