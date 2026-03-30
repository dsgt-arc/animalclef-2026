"""Render canonical shape and project pixel textures using the trained model.

1. Loads trained constrained turtle SDF checkpoint
2. Renders canonical mesh from multiple fixed viewpoints (nvdiffrast)
3. For sample images: predicts pose, projects pixels → canonical UV texture

Usage:
    Run via sbatch (needs GPU):
        sbatch jobs/run-script.sbatch scripts/render_and_project.py
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

# Setup paths
exp_root = Path(__file__).parents[1]
repo_root = exp_root.parents[3]
fauna_root = repo_root / "vendor" / "3DAnimals"

sys.path.insert(0, str(exp_root / "src"))
sys.path.insert(0, str(fauna_root))
os.chdir(fauna_root)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402


CKPT_PATH = exp_root / "artifacts/models/turtle-constrained/checkpoint50000.pth"
OUTPUT_DIR = exp_root / "artifacts/exploration/constrained_renders"
DATA_DIR = Path("~/scratch/animalclef-2026/data/animal-clef-2026").expanduser()
METADATA = DATA_DIR / "metadata.csv"
PADDED_DATA = exp_root / "artifacts/magicpony-data-padded/train"

UV_SIZE = 512
RENDER_SIZE = 256


def load_model():
    """Load the full trained MagicPony model with constrained SDF."""
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    from turtle_reid.model import build_turtle_model

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(fauna_root / "config"), version_base=None):
        cfg = compose(config_name="train_turtle_constrained")

    model = build_turtle_model(cfg.model)
    model.to("cuda")
    model.set_eval()

    # Load checkpoint
    ckpt = torch.load(str(CKPT_PATH), map_location="cuda", weights_only=False)
    model.load_model_state(ckpt)

    # Print learned params
    print("\nLearned anatomical parameters:")
    model.netBase.netShape.print_params()

    return model


def predict_and_project(model, image_paths, orientations, sample_names=None):
    """For each image, predict pose and project pixels to canonical UV space.

    Uses the model's learned pose predictor (not hand-coded orientations).
    Uses nvdiffrast for rasterization (same as MagicPony) to avoid camera convention issues.
    """
    import nvdiffrast.torch as dr
    from model.render.renderutils import xfm_points

    device = "cuda"

    # Get canonical mesh
    with torch.no_grad():
        prior_shape, _ = model.netBase(total_iter=50000, is_training=False)

    # Create cylindrical UV mapping on the canonical mesh
    # u = atan2(x, z) / (2*pi) + 0.5, v = (y - ymin) / (ymax - ymin)
    verts_t = prior_shape.v_pos[0]  # (V, 3)
    x, y, z = verts_t[:, 0], verts_t[:, 1], verts_t[:, 2]
    u = torch.atan2(x, z) / (2 * math.pi) + 0.5
    v = (y - y.min()) / (y.max() - y.min() + 1e-8)
    mesh_uvs = torch.stack([u, v], dim=-1)  # (V, 2)

    if sample_names is None:
        sample_names = [None] * len(image_paths)

    results = []
    for img_path, orient, sname in zip(image_paths, orientations, sample_names):
        print(f"\nProcessing: {img_path.name} ({orient})")

        # Load and preprocess image (same as MagicPony ImageDataset)
        img_pil = Image.open(img_path).convert("RGB")
        img_np = np.array(img_pil)
        img_h, img_w = img_np.shape[:2]

        # Load the padded version (what the model was trained on)
        if sname is None:
            sname = f"{img_path.parent.name}_{img_path.stem}"
        padded_dir = PADDED_DATA / sname
        if padded_dir.exists():
            padded_img = np.array(Image.open(padded_dir / "rgb.png").convert("RGB"))
            padded_mask = np.array(Image.open(padded_dir / "mask.png"))
        else:
            # Resize to 256x256
            padded_img = np.array(img_pil.resize((256, 256)))
            padded_mask = np.ones((256, 256), dtype=np.uint8) * 255

        # Prepare model input: (B=1, F=1, C=3, H=256, W=256)
        img_tensor = torch.tensor(padded_img, dtype=torch.float32, device=device)
        img_tensor = img_tensor.permute(2, 0, 1) / 255.0  # (3, 256, 256)
        img_tensor = img_tensor.unsqueeze(0).unsqueeze(0)  # (1, 1, 3, 256, 256)

        # Forward pass: predict pose
        with torch.no_grad():
            prior_shape_i, _ = model.netBase(total_iter=50000, is_training=False)
            (
                shape,
                pose_raw,
                pose,
                mvp,
                w2c,
                campos,
                texture,
                im_features,
                deformation,
                arti_params,
                light,
                forward_aux,
            ) = model.netInstance(
                img_tensor, prior_shape_i, epoch=0, total_iter=50000, is_training=False
            )

        # Extract predicted camera parameters
        pose_np = pose[0].cpu().numpy()
        trans = pose_np[9:]
        campos_np = campos[0].cpu().numpy()

        print(f"  Predicted translation: {trans}")
        print(f"  Camera position: {campos_np}")

        # Get the deformed mesh (after deformation if enabled)
        deformed_verts = shape.v_pos[0]  # (V, 3)
        deformed_faces = shape.t_pos_idx[0]  # (F, 3)

        # Rasterize with nvdiffrast using the same mvp MagicPony computed
        if model.glctx is None:
            model.glctx = dr.RasterizeGLContext()

        v_pos_clip = xfm_points(deformed_verts.unsqueeze(0), mvp, use_python=True)  # (1, V, 4)
        rast, _ = dr.rasterize(
            model.glctx,
            v_pos_clip.float().contiguous(),
            deformed_faces.int().contiguous(),
            (256, 256),
        )  # rast: (1, 256, 256, 4) — bary_u, bary_v, depth, face_id

        # Extract face IDs and barycentric coords
        face_ids = rast[0, :, :, 3].long() - 1  # nvdiffrast is 1-indexed, -1 = background
        visible = face_ids >= 0

        # Interpolate UV coordinates at each visible pixel
        # Use nvdiffrast interpolate for correct barycentric weighting
        mesh_uvs_attr = mesh_uvs.unsqueeze(0).contiguous()  # (1, V, 2)
        interp_uvs, _ = dr.interpolate(
            mesh_uvs_attr.float().contiguous(), rast, deformed_faces.int().contiguous()
        )  # (1, H, W, 2)
        interp_uvs = interp_uvs[0]  # (H, W, 2)

        # Get image pixels
        img_float = torch.tensor(padded_img, dtype=torch.float32, device=device) / 255.0
        mask_bool = torch.tensor(padded_mask > 127, device=device)

        # Only project foreground + visible pixels
        fg_visible = visible & mask_bool
        fg_pixel_uvs = interp_uvs[fg_visible]  # (N, 2)

        fg_uv_x = (fg_pixel_uvs[:, 0] * (UV_SIZE - 1)).long().clamp(0, UV_SIZE - 1)
        fg_uv_y = ((1 - fg_pixel_uvs[:, 1]) * (UV_SIZE - 1)).long().clamp(0, UV_SIZE - 1)

        fg_pixels = img_float[fg_visible]

        # Accumulate into UV texture
        uv_texture = torch.zeros(UV_SIZE, UV_SIZE, 3, device=device)
        uv_count = torch.zeros(UV_SIZE, UV_SIZE, 1, device=device)
        uv_texture.index_put_((fg_uv_y, fg_uv_x), fg_pixels, accumulate=True)
        uv_count.index_put_(
            (fg_uv_y, fg_uv_x),
            torch.ones(len(fg_uv_y), 1, device=device),
            accumulate=True,
        )
        uv_count = uv_count.clamp(min=1)
        uv_texture = (uv_texture / uv_count).cpu().numpy()
        uv_mask = (uv_count.squeeze(-1) > 0).cpu().numpy()

        n_visible = visible.sum().item()
        n_fg = fg_visible.sum().item()
        coverage = uv_mask.sum() / uv_mask.size
        print(f"  Rasterized: {n_visible} visible, {n_fg} fg-visible")
        print(f"  UV coverage: {coverage:.1%}")

        # Get the model's own rendered prediction for comparison
        with torch.no_grad():
            rendered = model.render(
                ["shaded"],
                shape,
                texture,
                mvp,
                w2c,
                campos,
                (256, 256),
                background="white",
                im_features=im_features,
                prior_shape=prior_shape_i,
                two_sided_shading=True,
                num_frames=1,
            )
        # rendered is list of (B, C, H, W) tensors
        render_tensor = rendered[0]  # (1, 4, 256, 256)
        # Convert NCHW → NHWC, take RGB (first 3 channels)
        model_render = render_tensor[0, :3].permute(1, 2, 0).clamp(0, 1).cpu().numpy()

        results.append(
            {
                "name": img_path.stem,
                "orient": orient,
                "original": padded_img,
                "mask": padded_mask,
                "uv_texture": uv_texture,
                "uv_mask": uv_mask,
                "coverage": coverage,
                "model_render": model_render,
            }
        )

    return results


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    print(f"Device: {device}")

    # Load model
    model = load_model()

    # ---- Project pixels onto canonical UV ----
    print("\n=== Projecting pixel textures ===")

    # Select sample images: one per orientation, prefer high-res
    df = pd.read_csv(METADATA)
    turtles = df[(df["dataset"] == "SeaTurtleID2022") & (df["split"] == "train")]

    test_orientations = ["left", "right", "topleft", "topright", "top"]
    selected = []

    def padded_sample_name(path_str):
        """Convert metadata path to padded sample dir name.

        e.g. 'images/SeaTurtleID2022/train/t001/CAluWEgwPX_1.JPG' -> 't001_CAluWEgwPX_1'
        """
        p = Path(path_str)
        return f"{p.parent.name}_{p.stem}"

    for orient in test_orientations:
        subset = turtles[turtles["orientation"] == orient]
        if len(subset) == 0:
            continue
        # Find a padded sample that exists
        for _, row in subset.sample(n=min(30, len(subset)), random_state=42).iterrows():
            sample_name = padded_sample_name(row["path"])
            padded_dir = PADDED_DATA / sample_name
            if padded_dir.exists():
                selected.append((DATA_DIR / row["path"], orient, sample_name))
                break

    print(f"Selected {len(selected)} images")
    for s in selected:
        print(f"  {s[1]}: {s[2]}")
    image_paths = [s[0] for s in selected]
    orientations = [s[1] for s in selected]
    sample_names = [s[2] for s in selected]

    results = predict_and_project(model, image_paths, orientations, sample_names)

    # Plot results: one row per image, columns: original | model render | UV texture | UV mask
    n = len(results)
    fig, axes = plt.subplots(n, 4, figsize=(16, 4 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    fig.suptitle("Constrained SDF: Predicted Pose → Pixel UV Projection", fontsize=16, y=1.01)

    for i, r in enumerate(results):
        axes[i, 0].imshow(r["original"])
        axes[i, 0].set_title(f"{r['orient']} — {r['name'][:20]}")
        axes[i, 0].axis("off")

        axes[i, 1].imshow(r["model_render"])
        axes[i, 1].set_title("Model render")
        axes[i, 1].axis("off")

        axes[i, 2].imshow(r["uv_texture"])
        axes[i, 2].set_title(f"UV texture ({r['coverage']:.0%})")
        axes[i, 2].axis("off")

        axes[i, 3].imshow(r["uv_mask"], cmap="gray")
        axes[i, 3].set_title("UV coverage")
        axes[i, 3].axis("off")

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "pixel_projection.png", dpi=150, bbox_inches="tight")
    print("\nSaved pixel projection results")

    # ---- Part 3: Same-identity comparison ----
    print("\n=== Same-identity UV consistency ===")
    multi_view = turtles.groupby("identity").filter(lambda x: len(x) >= 5)
    if len(multi_view) > 0:
        for identity in multi_view["identity"].unique()[:30]:
            id_imgs = turtles[turtles["identity"] == identity]
            left = id_imgs[id_imgs["orientation"] == "left"]
            right = id_imgs[id_imgs["orientation"] == "right"]
            if len(left) > 0 and len(right) > 0:
                # Check padded versions exist
                left_sname = padded_sample_name(left.iloc[0]["path"])
                right_sname = padded_sample_name(right.iloc[0]["path"])
                if (PADDED_DATA / left_sname).exists() and (PADDED_DATA / right_sname).exists():
                    paths = [DATA_DIR / left.iloc[0]["path"], DATA_DIR / right.iloc[0]["path"]]
                    orients = ["left", "right"]
                    snames = [left_sname, right_sname]
                    pair_results = predict_and_project(model, paths, orients, snames)

                    fig2, axes2 = plt.subplots(2, 4, figsize=(16, 8))
                    fig2.suptitle(
                        f"Same Turtle ({identity}): Left vs Right UV Comparison",
                        fontsize=14,
                    )
                    for j, r in enumerate(pair_results):
                        axes2[j, 0].imshow(r["original"])
                        axes2[j, 0].set_title(f"{r['orient']} view")
                        axes2[j, 0].axis("off")
                        axes2[j, 1].imshow(r["model_render"])
                        axes2[j, 1].set_title("Model render")
                        axes2[j, 1].axis("off")
                        axes2[j, 2].imshow(r["uv_texture"])
                        axes2[j, 2].set_title(f"UV texture ({r['coverage']:.0%})")
                        axes2[j, 2].axis("off")
                        axes2[j, 3].imshow(r["uv_mask"], cmap="gray")
                        axes2[j, 3].set_title("UV coverage")
                        axes2[j, 3].axis("off")

                    plt.tight_layout()
                    fig2.savefig(
                        OUTPUT_DIR / "same_identity_comparison.png",
                        dpi=150,
                        bbox_inches="tight",
                    )
                    print(f"Saved same-identity comparison for {identity}")
                    break

    print("\nDone!")


if __name__ == "__main__":
    main()
