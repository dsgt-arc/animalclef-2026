#!/usr/bin/env python3
"""Extract rendered images from tensorboard logs at key training steps."""

import io
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

TB_DIR = "users/anthony/experiments/008-sea-turtle-reid/artifacts/models/turtle-constrained/tensorboard_logs/20260330-033400/"
OUT_DIR = "users/anthony/experiments/008-sea-turtle-reid/artifacts/exploration/"


def load_tb_image(ea, tag, step):
    """Load a specific image from tensorboard by closest step."""
    events = ea.Images(tag)
    # Find closest step
    closest = min(events, key=lambda e: abs(e.step - step))
    img = Image.open(io.BytesIO(closest.encoded_image_string))
    return np.array(img), closest.step


def main():
    ea = EventAccumulator(TB_DIR, size_guidance={"images": 0})
    ea.Reload()

    # Key steps to visualize: early, mid-transition, post-transition, final
    target_steps = [1000, 5000, 10000, 20000, 30000, 40000, 50000]
    tags = [
        ("train_image/image_gt", "Ground Truth"),
        ("train_image/image_pred", "RGB Prediction"),
        ("train_image/mask_gt", "Mask GT"),
        ("train_image/mask_pred", "Mask Prediction"),
        ("train_image/albedo", "Albedo"),
        ("train_image/instance_geo_normal", "Surface Normals"),
    ]

    fig, axes = plt.subplots(
        len(tags), len(target_steps), figsize=(3 * len(target_steps), 3 * len(tags))
    )
    fig.suptitle("Constrained Turtle SDF — Training Progression", fontsize=16, y=1.01)

    for row, (tag, label) in enumerate(tags):
        for col, step in enumerate(target_steps):
            img, actual_step = load_tb_image(ea, tag, step)
            axes[row, col].imshow(img)
            axes[row, col].axis("off")
            if row == 0:
                axes[row, col].set_title(f"Step {actual_step}", fontsize=10)
            if col == 0:
                axes[row, col].set_ylabel(label, fontsize=10, rotation=90, labelpad=40)

    plt.tight_layout()
    out_path = f"{OUT_DIR}/constrained_sdf_progression.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
