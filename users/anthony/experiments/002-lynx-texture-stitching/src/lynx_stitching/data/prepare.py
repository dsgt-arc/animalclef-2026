"""CzechLynx data preparation for Fauna inference."""

from pathlib import Path
from typing import Iterator

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm


def load_image(path: str | Path) -> np.ndarray:
    """Load an image as a numpy array.

    Args:
        path: Path to image file.

    Returns:
        Image as numpy array (H, W, 3) in RGB format.
    """
    img = Image.open(path).convert("RGB")
    return np.array(img)


def resize_image(
    image: np.ndarray, size: int = 256, interpolation: str = "bilinear"
) -> np.ndarray:
    """Resize image to square dimensions.

    Args:
        image: Input image (H, W, 3).
        size: Target size (square).
        interpolation: Interpolation mode.

    Returns:
        Resized image (size, size, 3).
    """
    tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).float()
    resized = F.interpolate(
        tensor,
        size=(size, size),
        mode=interpolation,
        align_corners=False if interpolation != "nearest" else None,
    )
    return resized.squeeze(0).permute(1, 2, 0).numpy().clip(0, 255).astype(np.uint8)


def resize_mask(mask: np.ndarray, size: int = 256) -> np.ndarray:
    """Resize binary mask.

    Args:
        mask: Input mask (H, W) or (H, W, 1).
        size: Target size (square).

    Returns:
        Resized binary mask (size, size).
    """
    if mask.ndim == 3:
        mask = mask[:, :, 0]

    tensor = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).float()
    resized = F.interpolate(tensor, size=(size, size), mode="nearest")
    return (resized.squeeze().numpy() > 0.5).astype(np.uint8)


def generate_mask_sam3(image: np.ndarray) -> np.ndarray:
    """Generate foreground mask using SAM3.

    Args:
        image: Input image (H, W, 3).

    Returns:
        Binary mask (H, W).
    """
    # Placeholder - actual SAM3 integration would go here
    # For now, return a full mask (all foreground)
    h, w = image.shape[:2]
    return np.ones((h, w), dtype=np.uint8)


def prepare_image_for_fauna(
    image: np.ndarray,
    mask: np.ndarray | None = None,
    size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Prepare a single image for Fauna inference.

    Args:
        image: Input image (H, W, 3).
        mask: Optional foreground mask (H, W). Generated with SAM3 if None.
        size: Output size (square).

    Returns:
        Tuple of (resized_image, resized_mask).
    """
    # Generate mask if not provided
    if mask is None:
        mask = generate_mask_sam3(image)

    # Resize both
    resized_image = resize_image(image, size)
    resized_mask = resize_mask(mask, size)

    return resized_image, resized_mask


def save_fauna_input(
    image: np.ndarray,
    mask: np.ndarray,
    output_dir: Path,
    name: str,
) -> tuple[Path, Path]:
    """Save prepared image and mask in Fauna format.

    Fauna expects files named: {name}_rgb.png, {name}_mask.png

    Args:
        image: Prepared image (H, W, 3).
        mask: Prepared mask (H, W).
        output_dir: Output directory.
        name: Base filename (without extension).

    Returns:
        Tuple of (rgb_path, mask_path).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rgb_path = output_dir / f"{name}_rgb.png"
    mask_path = output_dir / f"{name}_mask.png"

    # Save RGB
    Image.fromarray(image).save(rgb_path)

    # Save mask (as RGB for Fauna compatibility)
    mask_rgb = np.stack([mask * 255] * 3, axis=-1).astype(np.uint8)
    Image.fromarray(mask_rgb).save(mask_path)

    return rgb_path, mask_path


def iter_czechlynx_images(
    dataset,
    individuals: list[str] | None = None,
    min_images: int = 1,
) -> Iterator[tuple[str, str, Path]]:
    """Iterate over CzechLynx images grouped by individual.

    Args:
        dataset: CzechLynx dataset instance.
        individuals: Optional list of individual IDs to filter.
        min_images: Minimum images per individual.

    Yields:
        Tuples of (individual_id, image_id, image_path).
    """
    df = dataset.df

    # Group by individual
    for identity, group in df.groupby("identity"):
        if individuals and identity not in individuals:
            continue
        if len(group) < min_images:
            continue

        for _, row in group.iterrows():
            image_path = Path(dataset.root) / row["path"]
            yield identity, row["image_id"], image_path


def prepare_czechlynx(
    root: str | Path,
    output_dir: str | Path,
    size: int = 256,
    individuals: list[str] | None = None,
    min_images: int = 1,
    use_existing_masks: bool = True,
    force: bool = False,
) -> dict[str, list[str]]:
    """Prepare CzechLynx dataset for Fauna inference.

    Args:
        root: Path to CzechLynx dataset root.
        output_dir: Output directory for prepared images.
        size: Output image size.
        individuals: Optional list of individual IDs to process.
        min_images: Minimum images per individual.
        use_existing_masks: Whether to use existing masks if available.
        force: Re-process images even if outputs already exist.

    Returns:
        Dictionary mapping individual IDs to list of prepared image names.
    """
    try:
        from wildlife_datasets.datasets import CzechLynx
    except ImportError:
        raise ImportError(
            "wildlife-datasets package required. "
            "Install with: pip install wildlife-datasets"
        )

    root = Path(root)
    output_dir = Path(output_dir)

    # Load dataset
    dataset = CzechLynx(root=str(root))

    # Track prepared images per individual
    prepared: dict[str, list[str]] = {}
    skipped = 0

    # Process images
    all_images = list(iter_czechlynx_images(dataset, individuals, min_images))
    for identity, image_id, image_path in tqdm(all_images, desc="Preparing images"):
        # Create individual directory
        individual_dir = output_dir / identity
        name = f"img_{image_id}"

        # Skip if sentinel exists (image fully prepared)
        sentinel = individual_dir / f"{name}_done"
        if not force and sentinel.exists():
            skipped += 1
            if identity not in prepared:
                prepared[identity] = []
            prepared[identity].append(name)
            continue

        individual_dir.mkdir(parents=True, exist_ok=True)

        # Load image
        image = load_image(image_path)

        # Try to load existing mask
        mask = None
        if use_existing_masks:
            mask_path = (
                image_path.with_suffix(".png").parent / f"{image_path.stem}_mask.png"
            )
            if mask_path.exists():
                mask = np.array(Image.open(mask_path).convert("L"))
                mask = (mask > 127).astype(np.uint8)

        # Prepare for Fauna
        resized_image, resized_mask = prepare_image_for_fauna(image, mask, size)

        # Save
        save_fauna_input(resized_image, resized_mask, individual_dir, name)

        # Sentinel: written last to mark this image as fully prepared
        sentinel.touch()

        # Track
        if identity not in prepared:
            prepared[identity] = []
        prepared[identity].append(name)

    processed = len(all_images) - skipped
    if skipped > 0:
        tqdm.write(f"Skipped {skipped}, processed {processed}")

    return prepared
