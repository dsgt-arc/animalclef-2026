#!/usr/bin/env python3
"""Plot training losses from constrained SDF training log."""

import re
import sys
import matplotlib.pyplot as plt
import numpy as np


def parse_log(path):
    pattern = re.compile(
        r"T(\d+)/\s+[\d.]+Hz\t"
        r"loss:\s+([\d.]+)\t"
        r"mask_loss:\s+([\d.]+)\t"
        r"mask_dt_loss:\s+([\d.]+)\t"
        r"mask_inv_dt_loss:\s+([\d.]+)\t"
        r"rgb_loss:\s+([\d.]+)\t"
        r"logit_loss:\s+([\d.]+)\t"
        r"logit_loss_target:\s+([\d.]+)\t"
        r"sdf_bce_reg_loss:\s+([\d.]+)\t"
        r"sdf_gradient_reg_loss:\s+([\d.]+)\t"
        r"(?:deform_reg_loss:\s+([\d.]+)\t)?"
        r"prior_normal_reg_loss:\s+([\d.]+)"
    )
    rows = []
    with open(path) as f:
        for line in f:
            m = pattern.search(line)
            if m:
                g = m.groups()
                rows.append(
                    {
                        "iter": int(g[0]),
                        "loss": float(g[1]),
                        "mask_loss": float(g[2]),
                        "mask_dt_loss": float(g[3]),
                        "mask_inv_dt_loss": float(g[4]),
                        "rgb_loss": float(g[5]),
                        "logit_loss": float(g[6]),
                        "logit_loss_target": float(g[7]),
                        "sdf_bce_reg": float(g[8]),
                        "sdf_gradient_reg": float(g[9]),
                        "deform_reg": float(g[10]) if g[10] else 0.0,
                        "prior_normal_reg": float(g[11]),
                    }
                )
    return rows


def main():
    log_path = (
        sys.argv[1]
        if len(sys.argv) > 1
        else ("users/anthony/experiments/008-sea-turtle-reid/logs/train-constrained-5837326.out")
    )
    rows = parse_log(log_path)
    print(f"Parsed {len(rows)} data points")

    # Subsample for plotting (every 100th point)
    step = max(1, len(rows) // 500)
    rows = rows[::step]

    iters = np.array([r["iter"] for r in rows])

    # 3 rows x 2 cols
    fig, axes = plt.subplots(3, 2, figsize=(14, 10), constrained_layout=True)
    fig.suptitle("Constrained Turtle SDF Training — Job 5837326 (50K iters)", fontsize=14)

    # Row 1: Mask loss, RGB loss
    ax = axes[0, 0]
    ax.plot(iters, [r["mask_loss"] for r in rows], color="tab:blue", linewidth=0.8)
    ax.set_ylabel("mask_loss")
    ax.set_title("Silhouette Loss")
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.plot(iters, [r["rgb_loss"] for r in rows], color="tab:orange", linewidth=0.8)
    ax.set_ylabel("rgb_loss")
    ax.set_title("RGB Reconstruction Loss")
    ax.grid(True, alpha=0.3)

    # Row 2: Logit loss, Logit loss target
    ax = axes[1, 0]
    ax.plot(iters, [r["logit_loss"] for r in rows], color="tab:green", linewidth=0.8)
    ax.set_ylabel("logit_loss")
    ax.set_title("Orientation Logit Loss")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    ax.plot(iters, [r["logit_loss_target"] for r in rows], color="tab:red", linewidth=0.8)
    ax.set_ylabel("logit_loss_target")
    ax.set_title("Orientation Target Loss")
    ax.grid(True, alpha=0.3)

    # Row 3: SDF gradient reg, Deform reg
    ax = axes[2, 0]
    ax.plot(iters, [r["sdf_gradient_reg"] for r in rows], color="tab:purple", linewidth=0.8)
    ax.set_ylabel("sdf_gradient_reg_loss")
    ax.set_title("SDF Gradient Regularization")
    ax.grid(True, alpha=0.3)

    ax = axes[2, 1]
    ax.plot(iters, [r["deform_reg"] for r in rows], color="tab:brown", linewidth=0.8)
    ax.set_ylabel("deform_reg_loss")
    ax.set_title("Deformation Regularization")
    ax.grid(True, alpha=0.3)

    for ax in axes.flat:
        ax.set_xlabel("Iteration")

    out_path = "users/anthony/experiments/008-sea-turtle-reid/artifacts/training_losses.png"
    fig.savefig(out_path, dpi=150)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
