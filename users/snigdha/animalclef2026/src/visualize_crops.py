"""Visualize crop heuristics on sample lynx images.

Produces a grid showing each orientation (left/right/front) with:
  - Original image
  - Torso crop box (centre 60%)
  - Orientation crop box (rows 20-80%, cols 15-85%, left/right only)

Output: results/plots/lynx_crop_visualization.png
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

DATA_ROOT = Path("/storage/home/hcoda1/4/spalamari3/scratch/AnimalCLEF2026")
OUT_DIR   = Path(__file__).parent.parent / "results" / "plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── load metadata with stdlib csv (no pandas) ────────────────────────────────
samples = {}
with open(DATA_ROOT / "metadata.csv") as f:
    for row in csv.DictReader(f):
        if row["species"] != "lynx" or row["split"] != "train":
            continue
        ori = row["orientation"]
        if ori in ("left", "right", "front") and ori not in samples:
            samples[ori] = row["path"]
        if len(samples) == 3:
            break

print("Sample images found:", samples)

# ── draw ──────────────────────────────────────────────────────────────────────
n_rows = len(samples)
n_cols = 3

fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
if n_rows == 1:
    axes = [axes]

for row_idx, (ori, rel_path) in enumerate(samples.items()):
    img = Image.open(DATA_ROOT / rel_path).convert("RGB")
    w, h = img.size

    t_left, t_right = int(0.20 * w), int(0.80 * w)
    t_top,  t_bottom = int(0.20 * h), int(0.80 * h)

    if ori in ("left", "right"):
        o_left, o_right = int(0.15 * w), int(0.85 * w)
        o_top,  o_bottom = int(0.20 * h), int(0.80 * h)
        has_ori = True
    else:
        has_ori = False

    for col_idx in range(n_cols):
        ax = axes[row_idx][col_idx]
        ax.imshow(img)
        ax.axis("off")

        if col_idx == 0:
            ax.set_title(f"Original  (orientation: {ori})", fontsize=11, fontweight="bold")

        elif col_idx == 1:
            ax.set_title("Torso Crop — centre 60%×60%\n(lime box)", fontsize=10)
            for (x0, y0, bw, bh) in [
                (0, 0, w, t_top), (0, t_bottom, w, h - t_bottom),
                (0, t_top, t_left, t_bottom - t_top),
                (t_right, t_top, w - t_right, t_bottom - t_top),
            ]:
                ax.add_patch(patches.Rectangle((x0, y0), bw, bh,
                    linewidth=0, facecolor="black", alpha=0.45))
            ax.add_patch(patches.Rectangle(
                (t_left, t_top), t_right - t_left, t_bottom - t_top,
                linewidth=3, edgecolor="lime", facecolor="none"))

        elif col_idx == 2:
            ax.set_title("Orientation Crop — rows 20-80%, cols 15-85%\n(orange box, left/right only)", fontsize=10)
            if has_ori:
                for (x0, y0, bw, bh) in [
                    (0, 0, w, o_top), (0, o_bottom, w, h - o_bottom),
                    (0, o_top, o_left, o_bottom - o_top),
                    (o_right, o_top, w - o_right, o_bottom - o_top),
                ]:
                    ax.add_patch(patches.Rectangle((x0, y0), bw, bh,
                        linewidth=0, facecolor="black", alpha=0.45))
                ax.add_patch(patches.Rectangle(
                    (o_left, o_top), o_right - o_left, o_bottom - o_top,
                    linewidth=3, edgecolor="orange", facecolor="none"))
            else:
                ax.text(0.5, 0.5, "No crop applied\n(front/back → full image)",
                        ha="center", va="center", transform=ax.transAxes,
                        fontsize=11, color="white",
                        bbox=dict(boxstyle="round", fc="black", alpha=0.6))

fig.suptitle("Lynx Crop Heuristics — Bounding Box Overlays", fontsize=14, fontweight="bold")
plt.tight_layout()

out_path = OUT_DIR / "lynx_crop_visualization.png"
fig.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"Saved → {out_path}")

