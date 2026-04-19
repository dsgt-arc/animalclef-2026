#!/bin/bash
#SBATCH --job-name=animalclef_baseline
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

# PACE / embers guidance: use a scratch-based UV environment inside job
export UV_PROJECT_ENVIRONMENT=${TMPDIR}/${SLURM_JOB_ID}/.venv
export UV_LINK_MODE=copy
export SCRATCHDIR=${SCRATCHDIR:-$HOME/scratch/animalclef-2026}

mkdir -p "$SCRATCHDIR"
mkdir -p logs

# Load modules as required on PACE; adjust module names to match site
module load cuda/11.7
module load python/3.10

# Create or activate uv env (interactive uv commands may differ on site)
# If `uv` is available and configured, prefer using uv. The following falls back to venv:
if command -v uv >/dev/null 2>&1; then
  uv create --python=3.10 --path "$UV_PROJECT_ENVIRONMENT"
  uv shell --path "$UV_PROJECT_ENVIRONMENT" --command "pip install -r $(pwd)/requirements.txt"
else
  python -m venv "$UV_PROJECT_ENVIRONMENT"
  source "$UV_PROJECT_ENVIRONMENT/bin/activate"
  pip install -r $(pwd)/requirements.txt
fi

# Run a sample training run (adjust args for full training)
python src/train_baseline.py --data-dir "$SCRATCHDIR" --epochs 1 --batch-size 32 --out model.pth
