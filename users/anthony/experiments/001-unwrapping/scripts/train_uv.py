#!/usr/bin/env python
"""Train UV mapping network for each image in the dataset."""

import json
from pathlib import Path

import numpy as np
import torch
import typer
import yaml
from PIL import Image
from tqdm import tqdm
from wildlife_datasets.datasets import SealID

from unwrapping.normals import load_normals
from unwrapping.unwrap import create_pixel_grid, unwrap_texture
from unwrapping.uv_network import UVTrainer

app = typer.Typer()


def sample_pixels(
    mask: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    """Sample pixel indices from masked region.

    Args:
        mask: Binary mask of valid pixels (H, W)
        batch_size: Number of pixels to sample

    Returns:
        Array of sampled (y, x) indices, shape (N, 2)
    """
    valid_y, valid_x = np.where(mask)
    n_valid = len(valid_y)

    if n_valid <= batch_size:
        return np.stack([valid_y, valid_x], axis=1)

    indices = np.random.choice(n_valid, batch_size, replace=False)
    return np.stack([valid_y[indices], valid_x[indices]], axis=1)


def train_single_image(
    image: np.ndarray,
    normals: np.ndarray,
    mask: np.ndarray,
    trainer: UVTrainer,
    pretrain_epochs: int = 100,
    train_epochs: int = 300,
    batch_size: int = 4096,
    verbose: bool = False,
) -> dict:
    """Train UV mapping for a single image.

    Args:
        image: Input image (H, W, 3)
        normals: Surface normals (H, W, 3)
        mask: Binary mask of valid pixels (H, W)
        trainer: UVTrainer instance
        pretrain_epochs: Number of pretraining epochs (smoothness only)
        train_epochs: Number of main training epochs
        batch_size: Pixels per batch
        verbose: Print progress

    Returns:
        Training statistics
    """
    h, w = image.shape[:2]
    device = trainer.device

    # Create normalized pixel coordinates
    coords_grid = create_pixel_grid(h, w, normalize=True)  # (H, W, 2)

    total_epochs = pretrain_epochs + train_epochs
    trainer.setup_scheduler(total_epochs)

    losses = []

    for epoch in range(total_epochs):
        # Sample pixels from masked region
        pixel_idx = sample_pixels(mask, batch_size)

        # Get coordinates and normals for sampled pixels
        coords = coords_grid[pixel_idx[:, 0], pixel_idx[:, 1]]  # (N, 2)
        pixel_normals = normals[pixel_idx[:, 0], pixel_idx[:, 1]]  # (N, 3)

        # Convert to tensors
        coords_t = torch.from_numpy(coords).float().to(device)
        normals_t = torch.from_numpy(pixel_normals).float().to(device)

        # Training step
        is_pretrain = epoch < pretrain_epochs
        loss_dict = trainer.train_step(coords_t, normals_t, pretrain=is_pretrain)

        losses.append(loss_dict["total_loss"])

        if verbose and (epoch + 1) % 50 == 0:
            phase = "pretrain" if is_pretrain else "train"
            print(
                f"Epoch {epoch + 1}/{total_epochs} ({phase}): loss={loss_dict['total_loss']:.4f}"
            )

    return {
        "final_loss": losses[-1],
        "mean_loss": np.mean(losses),
        "losses": losses,
    }


@app.command()
def train(
    config_path: Path = typer.Option(
        Path(__file__).parent.parent / "config.yaml",
        help="Path to config file",
    ),
    data_root: Path | None = typer.Option(
        None,
        help="Override dataset root path",
    ),
    normals_dir: Path | None = typer.Option(
        None,
        help="Override normals directory",
    ),
    checkpoint_dir: Path | None = typer.Option(
        None,
        help="Override checkpoint directory",
    ),
    texture_dir: Path | None = typer.Option(
        None,
        help="Override texture output directory",
    ),
    limit: int | None = typer.Option(
        None,
        help="Limit number of images to process",
    ),
    save_textures: bool = typer.Option(
        True,
        help="Save unwrapped textures",
    ),
    verbose: bool = typer.Option(
        False,
        help="Print training progress",
    ),
):
    """Train UV mapping network for each image in the dataset."""
    # Load config
    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Resolve paths
    dataset_root = Path(data_root or config["dataset"]["root"]).expanduser()
    normals_path = Path(normals_dir or config["normals"]["output_dir"]).expanduser()
    ckpt_path = Path(checkpoint_dir or config["artifacts"]["checkpoints"]).expanduser()
    tex_path = Path(texture_dir or config["unwrap"]["output_dir"]).expanduser()

    ckpt_path.mkdir(parents=True, exist_ok=True)
    if save_textures:
        tex_path.mkdir(parents=True, exist_ok=True)

    # Training parameters
    uv_config = config["uv_network"]
    output_size = tuple(config["unwrap"]["output_size"])

    print(f"Dataset root: {dataset_root}")
    print(f"Normals directory: {normals_path}")
    print(f"Checkpoint directory: {ckpt_path}")

    # Load dataset
    print("Loading SealID dataset...")
    dataset = SealID(str(dataset_root), img_load="full_mask")

    # Process images
    indices = range(len(dataset))
    if limit:
        indices = range(min(limit, len(dataset)))

    print(f"Training UV mapping for {len(indices)} images...")

    results = []

    for idx in tqdm(indices):
        # Get image info
        row = dataset.df.iloc[idx]
        image_id = row.get("image_id", str(idx))

        # Check if already processed
        ckpt_file = ckpt_path / f"{image_id}.pt"
        if ckpt_file.exists():
            continue

        # Load image with mask applied
        img, _ = dataset[idx]
        if isinstance(img, Image.Image):
            img = np.array(img)

        # Create mask from non-zero pixels (mask was applied by img_load='full_mask')
        mask = img.sum(axis=-1) > 0

        # Load normals
        normal_file = normals_path / f"{image_id}.npy"
        if not normal_file.exists():
            print(f"Warning: Normals not found for {image_id}, skipping")
            continue
        normals = load_normals(normal_file)

        # Initialize trainer for this image
        trainer = UVTrainer(
            num_frequencies=uv_config["fourier_L"],
            hidden_dim=uv_config["hidden_dim"],
            num_layers=uv_config["num_layers"],
            learning_rate=uv_config["learning_rate"],
            clip_threshold=uv_config["clip_threshold"],
        )

        # Train
        stats = train_single_image(
            img,
            normals,
            mask,
            trainer,
            pretrain_epochs=uv_config["pretrain_epochs"],
            train_epochs=uv_config["train_epochs"],
            batch_size=uv_config["batch_size"],
            verbose=verbose,
        )

        # Save checkpoint
        trainer.save(str(ckpt_file))

        # Generate and save unwrapped texture
        if save_textures:
            h, w = img.shape[:2]
            coords_grid = create_pixel_grid(h, w, normalize=True)
            coords_t = torch.from_numpy(coords_grid).float().to(trainer.device)
            normals_t = torch.from_numpy(normals).float().to(trainer.device)

            uv_coords = trainer.predict(coords_t, normals_t).cpu().numpy()
            texture = unwrap_texture(img, uv_coords, mask, output_size)

            tex_file = tex_path / f"{image_id}.png"
            Image.fromarray(texture).save(tex_file)

        results.append(
            {
                "image_id": image_id,
                "final_loss": stats["final_loss"],
            }
        )

    # Save training summary
    summary_file = ckpt_path / "training_summary.json"
    with open(summary_file, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Done! Checkpoints saved to {ckpt_path}")
    if save_textures:
        print(f"Textures saved to {tex_path}")


@app.command()
def train_single(
    image_path: Path = typer.Argument(..., help="Path to input image"),
    normals_path: Path = typer.Argument(..., help="Path to normals .npy file"),
    output_path: Path = typer.Argument(..., help="Path to save unwrapped texture"),
    checkpoint_path: Path | None = typer.Option(
        None,
        help="Path to save model checkpoint",
    ),
    pretrain_epochs: int = typer.Option(100, help="Pretraining epochs"),
    train_epochs: int = typer.Option(300, help="Training epochs"),
):
    """Train UV mapping for a single image."""
    # Load image
    img = np.array(Image.open(image_path).convert("RGB"))
    mask = img.sum(axis=-1) > 0

    # Load normals
    normals = load_normals(normals_path)

    # Initialize trainer
    trainer = UVTrainer()

    # Train
    print(f"Training for {pretrain_epochs + train_epochs} epochs...")
    stats = train_single_image(
        img,
        normals,
        mask,
        trainer,
        pretrain_epochs=pretrain_epochs,
        train_epochs=train_epochs,
        verbose=True,
    )

    # Save checkpoint
    if checkpoint_path:
        trainer.save(str(checkpoint_path))
        print(f"Saved checkpoint to {checkpoint_path}")

    # Generate unwrapped texture
    h, w = img.shape[:2]
    coords_grid = create_pixel_grid(h, w, normalize=True)
    coords_t = torch.from_numpy(coords_grid).float().to(trainer.device)
    normals_t = torch.from_numpy(normals).float().to(trainer.device)

    uv_coords = trainer.predict(coords_t, normals_t).cpu().numpy()
    texture = unwrap_texture(img, uv_coords, mask)

    Image.fromarray(texture).save(output_path)
    print(f"Saved unwrapped texture to {output_path}")
    print(f"Final loss: {stats['final_loss']:.4f}")


if __name__ == "__main__":
    app()
