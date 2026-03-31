"""Extract MegaDescriptor embeddings for original and SR-enhanced images.

Produces two embedding sets per species:
  - {species}_original.npz: embeddings from original images
  - {species}_sr.npz: embeddings using SR images where available, originals otherwise
"""

from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from typer import Argument, Option, Typer

app = Typer()

MEGADESCRIPTOR_TRANSFORM = T.Compose(
    [
        T.Resize((384, 384)),
        T.ToTensor(),
        T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ]
)


class ImageListDataset(Dataset):
    """Simple dataset that loads images from a list of paths."""

    def __init__(self, paths: list[Path], transform=None):
        self.paths = paths
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img


def build_model(device: str = "cuda"):
    """Load MegaDescriptor-L-384."""
    print("Loading MegaDescriptor-L-384...")
    model = timm.create_model(
        "hf-hub:BVRA/MegaDescriptor-L-384", num_classes=0, pretrained=True
    )
    model = model.to(device).eval()
    return model


@torch.no_grad()
def extract(
    model: torch.nn.Module,
    paths: list[Path],
    batch_size: int = 32,
    device: str = "cuda",
) -> np.ndarray:
    """Extract embeddings for a list of image paths."""
    dataset = ImageListDataset(paths, transform=MEGADESCRIPTOR_TRANSFORM)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=4, pin_memory=True)

    all_embeddings = []
    for batch in tqdm(loader, desc="Extracting embeddings"):
        batch = batch.to(device)
        emb = model(batch)
        all_embeddings.append(emb.cpu().numpy())

    return np.concatenate(all_embeddings, axis=0)


def extract_for_species(
    model: torch.nn.Module,
    meta: pd.DataFrame,
    data_root: Path,
    sr_manifest: pd.DataFrame | None,
    species: str,
    output_dir: Path,
    batch_size: int,
    device: str,
):
    """Extract original and SR embeddings for one species."""
    sp_meta = meta[meta["dataset"] == species].copy()
    if sp_meta.empty:
        print(f"No images found for {species}, skipping.")
        return

    print(f"\n=== {species}: {len(sp_meta)} images ===")

    image_ids = sp_meta["image_id"].values
    original_paths = [data_root / p for p in sp_meta["path"]]

    # --- Original embeddings ---
    print("Extracting original embeddings...")
    original_emb = extract(model, original_paths, batch_size, device)
    np.savez(
        output_dir / f"{species}_original.npz",
        embeddings=original_emb,
        image_ids=image_ids,
        splits=sp_meta["split"].values,
    )
    print(f"  Saved: {species}_original.npz ({original_emb.shape})")

    # --- SR-enhanced embeddings ---
    # Use SR images where available, originals otherwise
    if sr_manifest is not None:
        sr_lookup = dict(zip(sr_manifest["image_id"], sr_manifest["sr_path"]))
        sr_count = 0
        sr_paths = []
        for img_id, orig_path in zip(image_ids, original_paths):
            if img_id in sr_lookup:
                sr_paths.append(Path(sr_lookup[img_id]))
                sr_count += 1
            else:
                sr_paths.append(orig_path)

        print(
            f"Extracting SR embeddings ({sr_count} SR + {len(sr_paths) - sr_count} original)..."
        )
        sr_emb = extract(model, sr_paths, batch_size, device)
        np.savez(
            output_dir / f"{species}_sr.npz",
            embeddings=sr_emb,
            image_ids=image_ids,
            splits=sp_meta["split"].values,
        )
        print(f"  Saved: {species}_sr.npz ({sr_emb.shape})")
    else:
        print("  No SR manifest provided, skipping SR embeddings.")


@app.command()
def main(
    data_root: Path = Argument(..., help="Path to animal-clef-2026 data root"),
    sr_manifest: Path = Option(
        "artifacts/sr-images/manifest.csv", help="SR manifest CSV from apply_sr.py"
    ),
    output_dir: Path = Option("artifacts/embeddings", help="Output directory"),
    batch_size: int = Option(32, help="Batch size for embedding extraction"),
    device: str = Option("cuda", help="Device"),
):
    """Extract MegaDescriptor embeddings for original and SR-enhanced images."""
    output_dir.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(data_root / "metadata.csv")

    # Load SR manifest if available
    manifest = None
    if sr_manifest.exists():
        manifest = pd.read_csv(sr_manifest)
        print(f"Loaded SR manifest: {len(manifest)} SR images")
    else:
        print(f"No SR manifest at {sr_manifest}, extracting originals only.")

    model = build_model(device)

    for species in ["SeaTurtleID2022", "LynxID2025"]:
        extract_for_species(
            model, meta, data_root, manifest, species, output_dir, batch_size, device
        )

    print("\nDone!")


if __name__ == "__main__":
    app()
