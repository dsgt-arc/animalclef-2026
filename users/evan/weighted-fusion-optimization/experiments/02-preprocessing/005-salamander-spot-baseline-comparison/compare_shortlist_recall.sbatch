#!/bin/bash
#SBATCH -J ac26-spot-short
#SBATCH -A animalsclef
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH -t 04:00:00
#SBATCH -p b.q
#SBATCH -o experiments/02-preprocessing/005-salamander-spot-baseline-comparison/slurm-shortlist-%j.out
#SBATCH -e experiments/02-preprocessing/005-salamander-spot-baseline-comparison/slurm-shortlist-%j.err

set -euxo pipefail

cd /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  export TMPDIR="/tmp/animalclef-${USER}-${SLURM_JOB_ID}"
  mkdir -p "$TMPDIR"
  export UV_PROJECT_ENVIRONMENT="${TMPDIR}/.venv"
else
  export UV_PROJECT_ENVIRONMENT=~/scratch/animalclef-2026/.venv
fi
export UV_LINK_MODE=copy
export HF_HOME=~/scratch/animalclef-2026/hf_cache
export TORCH_HOME=~/scratch/animalclef-2026/torch_cache
mkdir -p "$HF_HOME" "$TORCH_HOME"

CONFIG_A="${CONFIG_A:-experiments/02-preprocessing/005-salamander-spot-baseline-comparison/config.yaml}"
CONFIG_B="${CONFIG_B:-experiments/02-preprocessing/005-salamander-spot-baseline-comparison/configs/megadescriptor-pad.yaml}"
OUT_DIR="${OUT_DIR:-experiments/02-preprocessing/005-salamander-spot-baseline-comparison/artifacts/shortlist-recall-global-compare}"

uv run python \
  experiments/02-preprocessing/005-salamander-spot-baseline-comparison/scripts/compare_shortlist_recall_global_variants.py \
  --config-a "${CONFIG_A}" \
  --config-b "${CONFIG_B}" \
  --out-dir "${OUT_DIR}"
