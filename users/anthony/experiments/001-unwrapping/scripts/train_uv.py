#!/usr/bin/env python
"""Train UV mapping network for each image in the dataset."""

import json
import time
from pathlib import Path

import numpy as np
import torch
import typer
import yaml
from PIL import Image
from tqdm import tqdm
from wildlife_datasets.datasets import SealIDSegmented

from unwrapping.normals import load_normals
from unwrapping.unwrap import (
    create_pixel_grid,
    smooth_uv_field,
    unwrap_texture,
    unwrap_texture_remap,
)
from unwrapping.uv_network import UVTrainer

app = typer.Typer()


def train_single_image(
    image: np.ndarray,
    normals: np.ndarray,
    mask: np.ndarray,
    trainer: UVTrainer,
    proxy_uv: np.ndarray | None = None,
    pretrain_epochs: int = 100,
    train_epochs: int = 300,
    batch_size: int = 0,
    verbose: bool = False,
    writer=None,
    image_idx: int = 0,
) -> dict:
    """Train UV mapping for a single image.

    Args:
        image: Input image (H, W, 3)
        normals: Surface normals (H, W, 3)
        mask: Binary mask of valid pixels (H, W)
        trainer: UVTrainer instance
        proxy_uv: Reference UV coordinates (H, W, 2) from LSCM/Laplacian.
            If None, falls back to normalized pixel coordinates (identity).
        pretrain_epochs: Number of pretraining epochs (smoothness only)
        train_epochs: Number of main training epochs
        batch_size: Pixels per batch (0 = all foreground pixels)
        verbose: Print progress
        writer: Optional TensorBoard SummaryWriter
        image_idx: Image index for TensorBoard logging

    Returns:
        Training statistics
    """
    h, w = image.shape[:2]
    device = trainer.device

    # Create normalized pixel coordinates
    coords_grid = create_pixel_grid(h, w, normalize=True)  # (H, W, 2)

    # Pre-compute all foreground coords + normals and move to GPU once
    valid_y, valid_x = np.where(mask)
    all_coords = coords_grid[valid_y, valid_x]  # (N_fg, 2)
    all_normals = normals[valid_y, valid_x]  # (N_fg, 3)
    all_coords_t = torch.from_numpy(all_coords).float().to(device).requires_grad_(True)
    all_normals_t = torch.from_numpy(all_normals).float().to(device)
    n_foreground = all_coords_t.shape[0]

    # Prepare proxy UV targets
    if proxy_uv is not None:
        all_proxy = proxy_uv[valid_y, valid_x]  # (N_fg, 2)
        all_proxy_t = torch.from_numpy(all_proxy).float().to(device)
    else:
        all_proxy_t = None

    use_subsampling = batch_size > 0 and batch_size < n_foreground

    total_epochs = pretrain_epochs + train_epochs
    trainer.setup_scheduler(total_epochs)

    losses = []
    t0 = time.perf_counter()

    for epoch in range(total_epochs):
        if use_subsampling:
            perm = torch.randperm(n_foreground, device=device)[:batch_size]
            # Indexing detaches; re-enable grad for Jacobian computation
            coords_t = all_coords_t[perm].detach().requires_grad_(True)
            normals_t = all_normals_t[perm]
            proxy_t = all_proxy_t[perm] if all_proxy_t is not None else None
        else:
            coords_t = all_coords_t
            normals_t = all_normals_t
            proxy_t = all_proxy_t

        # Training step
        is_pretrain = epoch < pretrain_epochs
        loss_dict = trainer.train_step(
            coords_t, normals_t, proxy_uv=proxy_t, pretrain=is_pretrain
        )

        losses.append(loss_dict["total_loss"])

        if verbose and (epoch + 1) % 25 == 0:
            phase = "pretrain" if is_pretrain else "train"
            parts = [f"loss={loss_dict['total_loss']:.4f}"]
            if not is_pretrain:
                parts.append(f"iso={loss_dict['isometry_loss']:.4f}")
                parts.append(f"conf={loss_dict['conformal_loss']:.4f}")
            parts.append(f"proxy={loss_dict['proxy_loss']:.4f}")
            print(f"Epoch {epoch + 1}/{total_epochs} ({phase}): {' '.join(parts)}")

        # TensorBoard logging every 10 epochs
        if writer is not None and (epoch + 1) % 10 == 0:
            global_step = image_idx * total_epochs + epoch
            writer.add_scalar(
                f"loss/total/image_{image_idx}", loss_dict["total_loss"], global_step
            )
            writer.add_scalar(
                f"loss/proxy/image_{image_idx}",
                loss_dict["proxy_loss"],
                global_step,
            )
            writer.add_scalar(
                f"loss/isometry/image_{image_idx}",
                loss_dict["isometry_loss"],
                global_step,
            )
            writer.add_scalar(
                f"loss/conformal/image_{image_idx}",
                loss_dict["conformal_loss"],
                global_step,
            )
            writer.add_scalar(
                f"loss/normal_z/image_{image_idx}",
                loss_dict["normal_z_loss"],
                global_step,
            )

    elapsed = time.perf_counter() - t0
    final_loss = losses[-1]

    # Compute convergence indicator: first epoch within 1.1x final loss
    convergence_epoch = total_epochs
    threshold = final_loss * 1.1
    for i, loss_val in enumerate(losses):
        if loss_val <= threshold:
            convergence_epoch = i
            break

    # TensorBoard per-image summary
    if writer is not None:
        writer.add_scalar("throughput/seconds_per_image", elapsed, image_idx)
        writer.add_scalar(
            "throughput/epochs_per_second", total_epochs / elapsed, image_idx
        )
        writer.add_scalar("summary/final_loss", final_loss, image_idx)
        writer.add_scalar("summary/foreground_pixels", n_foreground, image_idx)
        writer.add_scalar("summary/convergence_epoch", convergence_epoch, image_idx)
        if torch.cuda.is_available():
            try:
                writer.add_scalar(
                    "gpu/utilization_pct",
                    torch.cuda.utilization(),
                    image_idx,
                )
            except ModuleNotFoundError:
                pass
            writer.add_scalar(
                "gpu/memory_allocated_mb",
                torch.cuda.memory_allocated() / 1e6,
                image_idx,
            )
            writer.add_scalar(
                "gpu/memory_reserved_mb",
                torch.cuda.memory_reserved() / 1e6,
                image_idx,
            )

    return {
        "final_loss": final_loss,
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
    shard_index: int = typer.Option(
        0,
        help="Shard index for distributed processing",
    ),
    num_shards: int = typer.Option(
        1,
        help="Total number of shards",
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
    logs_path = Path(config["artifacts"]["logs"]).expanduser()
    proxy_uv_path = Path(
        config.get("uv_network", {}).get("proxy_uv_dir", "")
        or config.get("lscm", {}).get("uv_dir", "")
    ).expanduser()

    ckpt_path.mkdir(parents=True, exist_ok=True)
    if save_textures:
        tex_path.mkdir(parents=True, exist_ok=True)

    # Setup TensorBoard
    tb_dir = logs_path / "tensorboard"
    tb_dir.mkdir(parents=True, exist_ok=True)
    from torch.utils.tensorboard import SummaryWriter

    writer = SummaryWriter(log_dir=str(tb_dir))
    print(f"TensorBoard logs: {tb_dir}")

    # Training parameters
    uv_config = config["uv_network"]
    output_size = tuple(config["unwrap"]["output_size"])

    segmented_root = Path(
        config["dataset"].get("segmented_root", str(dataset_root) + "Segmented")
    ).expanduser()

    print(f"Dataset root: {dataset_root}")
    print(f"Segmented root: {segmented_root}")
    print(f"Normals directory: {normals_path}")
    print(f"Proxy UV directory: {proxy_uv_path}")
    print(f"Checkpoint directory: {ckpt_path}")

    # Load segmented dataset (background-removed images for mask + texture)
    print("Loading SealIDSegmented dataset...")
    dataset = SealIDSegmented(str(segmented_root), img_load="full")

    # Build index list with optional limit, then shard
    all_indices = list(range(len(dataset)))
    if limit:
        all_indices = all_indices[: min(limit, len(dataset))]

    # Interleaved sharding for even distribution of variable-cost images
    shard_indices = all_indices[shard_index::num_shards]

    print(
        f"Training UV mapping for {len(shard_indices)} images "
        f"(shard {shard_index}/{num_shards})..."
    )

    results = []

    for idx in tqdm(shard_indices):
        # Get image info
        row = dataset.df.iloc[idx]
        image_id = row.get("image_id", str(idx))

        # Skip if checkpoint (and texture if requested) already exist
        ckpt_file = ckpt_path / f"{image_id}.pt"
        tex_file = tex_path / f"{image_id}.png"
        if ckpt_file.exists() and (not save_textures or tex_file.exists()):
            continue

        # Load segmented image (background already removed)
        img = dataset[idx]
        if isinstance(img, Image.Image):
            img = np.array(img)

        # Create mask from non-zero pixels (segmented images have black background)
        mask = img.sum(axis=-1) > 0

        # Load normals
        normal_file = normals_path / f"{image_id}.npy"
        if not normal_file.exists():
            print(f"Warning: Normals not found for {image_id}, skipping")
            continue

        normals = load_normals(normal_file)

        # Load proxy UV map (LSCM) if available
        proxy_uv = None
        proxy_file = proxy_uv_path / f"{image_id}.npy"
        if proxy_file.exists():
            proxy_uv = np.load(proxy_file)

        # Initialize trainer for this image
        trainer = UVTrainer(
            num_frequencies=uv_config["fourier_L"],
            hidden_dim=uv_config["hidden_dim"],
            num_layers=uv_config["num_layers"],
            learning_rate=uv_config["learning_rate"],
            clip_threshold=uv_config["clip_threshold"],
            lambda_prox=uv_config.get("lambda_prox", 0.2),
            lambda_z=uv_config.get("lambda_z", 0.01),
            lambda_conformal=uv_config.get("lambda_conformal", 0.1),
            architecture=uv_config.get("architecture", "fourier"),
        )

        # Train
        stats = train_single_image(
            img,
            normals,
            mask,
            trainer,
            proxy_uv=proxy_uv,
            pretrain_epochs=uv_config["pretrain_epochs"],
            train_epochs=uv_config["train_epochs"],
            batch_size=uv_config["batch_size"],
            verbose=verbose,
            writer=writer,
            image_idx=idx,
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

    writer.close()

    # Skip summary for sharded runs (incomplete data)
    if num_shards > 1:
        print(f"Done shard {shard_index}! Checkpoints saved to {ckpt_path}")
        if save_textures:
            print(f"Textures saved to {tex_path}")
        return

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
    batch_size: int = typer.Option(4096, help="Pixels per batch (0 = all)"),
    proxy_uv_path: Path | None = typer.Option(
        None,
        help="Path to proxy UV .npy file (LSCM/Laplacian)",
    ),
    tb_dir: Path | None = typer.Option(
        None,
        help="TensorBoard log directory (default: alongside output)",
    ),
    architecture: str = typer.Option(
        "fourier",
        help="Network architecture: 'fourier' or 'siren'",
    ),
    lambda_prox: float = typer.Option(1.0, help="Proxy loss weight"),
    lambda_conformal: float = typer.Option(0.0, help="Conformal regularization weight"),
    unwrap_method: str = typer.Option(
        "remap",
        help="Unwrap method: 'delaunay' (original) or 'remap' (griddata, better for noisy UVs)",
    ),
    uv_sigma: float = typer.Option(
        0.0,
        help="Gaussian smoothing sigma for UV field (0 = disabled)",
    ),
):
    """Train UV mapping for a single image."""
    # Load image
    img = np.array(Image.open(image_path).convert("RGB"))
    mask = img.sum(axis=-1) > 0

    # Load normals
    normals = load_normals(normals_path)

    # Load proxy UV map if provided
    proxy_uv = None
    if proxy_uv_path is not None and proxy_uv_path.exists():
        proxy_uv = np.load(proxy_uv_path)
        print(f"Using proxy UV from {proxy_uv_path}")

    # Setup TensorBoard
    from torch.utils.tensorboard import SummaryWriter

    log_dir = tb_dir or (output_path.parent / "tensorboard")
    log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(log_dir))
    print(f"TensorBoard logs: {log_dir}")

    # Initialize trainer
    print(
        f"Architecture: {architecture}, lambda_prox={lambda_prox}, lambda_conformal={lambda_conformal}"
    )
    trainer = UVTrainer(
        architecture=architecture,
        lambda_prox=lambda_prox,
        lambda_conformal=lambda_conformal,
    )

    # Train
    print(f"Training for {pretrain_epochs + train_epochs} epochs...")
    stats = train_single_image(
        img,
        normals,
        mask,
        trainer,
        proxy_uv=proxy_uv,
        pretrain_epochs=pretrain_epochs,
        train_epochs=train_epochs,
        batch_size=batch_size,
        verbose=True,
        writer=writer,
    )

    writer.close()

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

    # Optional UV smoothing
    if uv_sigma > 0:
        print(f"Smoothing UV field with sigma={uv_sigma}")
        uv_coords = smooth_uv_field(uv_coords, mask, sigma=uv_sigma)

    # Unwrap with selected method
    if unwrap_method == "remap":
        print("Using griddata remap unwrapping")
        texture = unwrap_texture_remap(img, uv_coords, mask)
    else:
        print("Using Delaunay unwrapping")
        texture = unwrap_texture(img, uv_coords, mask)

    Image.fromarray(texture).save(output_path)
    print(f"Saved unwrapped texture to {output_path}")
    print(f"Final loss: {stats['final_loss']:.4f}")


if __name__ == "__main__":
    app()
