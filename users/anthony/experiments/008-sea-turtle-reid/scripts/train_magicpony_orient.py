"""Vanilla MagicPony + orientation supervision (v5).

Uses the standard free-form SDF (no constraints) with orientation
labels encoded in video_frame_id to supervise the pose predictor.

The vendor AnimalModel.forward was patched to call model.orient_loss_fn
if set. This script sets that function.

Usage:
    sbatch jobs/run-train-orient.sbatch
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

exp_root = Path(__file__).parents[1]
repo_root = exp_root.parents[3]
fauna_root = repo_root / "vendor" / "3DAnimals"

sys.path.insert(0, str(exp_root / "src"))
sys.path.insert(0, str(fauna_root))
os.chdir(fauna_root)

import hydra  # noqa: E402
import torch  # noqa: E402
from omegaconf import DictConfig  # noqa: E402

from model import Trainer, build_model  # noqa: E402

# Orientation ID → camera direction (unit vector of camera position)
# Convention: azim=0 → back (-Z), azim=180 → front (+Z)
ORIENT_DIRECTIONS = {}
ORIENT_TARGETS = {
    1: (-90, 0),  # left
    2: (90, 0),  # right
    3: (-90, 30),  # topleft
    4: (90, 30),  # topright
    5: (180, 60),  # top
    6: (180, 0),  # front
    7: (180, -30),  # down
}
for oid, (azim_deg, elev_deg) in ORIENT_TARGETS.items():
    azim = math.radians(azim_deg)
    elev = math.radians(elev_deg)
    cx = math.cos(elev) * math.sin(azim)
    cy = math.sin(elev)
    cz = -math.cos(elev) * math.cos(azim)
    norm = math.sqrt(cx**2 + cy**2 + cz**2)
    ORIENT_DIRECTIONS[oid] = torch.tensor([cx / norm, cy / norm, cz / norm])


def orientation_loss(campos, orient_ids, total_iter):
    """Cosine distance between predicted camera direction and orientation target.

    Args:
        campos: (N, 3) predicted camera positions
        orient_ids: (N,) integer orientation IDs (0=unknown, 1-7=orientations)
        total_iter: training iteration (for loss ramping)

    Returns:
        scalar loss
    """
    device = campos.device
    N = len(campos)

    pred_dir = campos / (campos.norm(dim=-1, keepdim=True) + 1e-8)

    target_dir = torch.zeros(N, 3, device=device)
    valid = torch.zeros(N, dtype=torch.bool, device=device)

    for oid, direction in ORIENT_DIRECTIONS.items():
        mask = orient_ids == oid
        if mask.any():
            target_dir[mask] = direction.to(device)
            valid[mask] = True

    if not valid.any():
        return torch.tensor(0.0, device=device)

    cos_sim = (pred_dir[valid] * target_dir[valid]).sum(dim=-1)
    loss = (1 - cos_sim).mean()

    # Ramp weight: strong early to bootstrap poses, then decay to let
    # reconstruction losses refine
    if total_iter < 2000:
        weight = 5.0  # strong: bootstrap correct quadrant
    elif total_iter < 10000:
        weight = 2.0  # moderate: still guiding
    else:
        weight = 0.5  # gentle: let reconstruction dominate

    return loss * weight


@hydra.main(
    config_path=str(fauna_root / "config"),
    config_name="train_turtle_constrained",
    version_base=None,
)
def main(cfg: DictConfig):
    model = build_model(cfg.model)

    # Set orientation loss function (read by patched AnimalModel.forward)
    model.orient_loss_fn = orientation_loss

    print("\nVanilla MagicPony + orientation supervision (v5)")
    print(f"SDF type: {type(model.netBase.netShape).__name__}")
    print(f"SDF params: {sum(p.numel() for p in model.netBase.netShape.parameters()):,}")

    trainer = Trainer(cfg, model)

    if cfg.run_train:
        trainer.train()
    if cfg.run_test:
        trainer.test()


if __name__ == "__main__":
    main()
