"""Training entry point for constrained turtle head MagicPony.

Replaces the free-form SDF with a 9-parameter analytic turtle head SDF,
then runs MagicPony's standard training loop.

Usage:
    cd vendor/3DAnimals
    python ../../users/anthony/experiments/008-sea-turtle-reid/scripts/train_constrained.py \
        --config-name train_turtle_constrained \
        dataset.train_data_dir=data/magicpony/seaturtle-padded/train \
        checkpoint_dir=<output_dir>
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Setup paths: experiment src + vendor code
exp_root = Path(__file__).parents[1]
repo_root = exp_root.parents[3]
fauna_root = repo_root / "vendor" / "3DAnimals"

sys.path.insert(0, str(exp_root / "src"))
sys.path.insert(0, str(fauna_root))

# Must run from vendor/3DAnimals for tets data
os.chdir(fauna_root)

import hydra  # noqa: E402
from omegaconf import DictConfig  # noqa: E402

from model import Trainer  # noqa: E402
from turtle_reid.model import build_turtle_model  # noqa: E402


# Use vendor config dir (has model/magicpony.yaml, dataset/image.yaml, base.yaml).
# Our config is symlinked into it by the sbatch script.
@hydra.main(
    config_path=str(fauna_root / "config"),
    config_name="train_turtle_constrained",
    version_base=None,
)
def main(cfg: DictConfig):
    model = build_turtle_model(cfg.model)

    # Print the anatomical parameters
    print("\nTurtle head anatomical parameters (initial):")
    model.netBase.netShape.print_params()
    print()

    trainer = Trainer(cfg, model)

    if cfg.run_train:
        trainer.train()
    if cfg.run_test:
        trainer.test()


if __name__ == "__main__":
    main()
