#!/bin/bash
#SBATCH --job-name=001-ws-sam3-masks
#SBATCH --output=/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/001-ws-sam3-masks/artifacts/slurm-001-ws-sam3-masks-%j.out
#SBATCH --error=/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/001-ws-sam3-masks/artifacts/slurm-001-ws-sam3-masks-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=30:00:00
#SBATCH --partition=b.q

# Exit on error
set -e

# Print job info
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start time: $(date)"
echo "Working directory: $(pwd)"

if [[ -z "${SLURM_JOB_ID:-}" || -z "${TMPDIR:-}" ]]; then
    echo "SLURM_JOB_ID and TMPDIR must be set"
    exit 1
fi

export UV_PROJECT_ENVIRONMENT="${TMPDIR}/${SLURM_JOB_ID}/.venv"
export UV_LINK_MODE=copy
export UV_COMPILE_BYTECODE=1
export PYTHONPYCACHEPREFIX="${TMPDIR}/${SLURM_JOB_ID}/pycache"
export HF_HOME="${HOME}/scratch/animalclef-2026/.cache/huggingface"
export TORCH_HOME="${HOME}/scratch/animalclef-2026/.cache/torch"
mkdir -p "${PYTHONPYCACHEPREFIX}"

# Navigate to repo root
cd /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline

# Sync environment (adjust as needed)
uv sync --frozen --extra sam3

# Artifacts directory
EXPERIMENT_DIR="/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/001-ws-sam3-masks"
ARTIFACTS_DIR="${EXPERIMENT_DIR}/artifacts"
ANALYSIS_SCRIPT="/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline/experiments/_analyze_experiment.sh"
mkdir -p "${ARTIFACTS_DIR}"

# Configuration
DATA_ROOT="${HOME}/scratch/animalclef"
DATASET="whaleshark"
MASK_PROMPT="auto"
BATCH_SIZE=32
DEVICE="cuda"

uv run python -m wildfusion_baseline sam3-masks \
    --data-root "${DATA_ROOT}" \
    --dataset "${DATASET}" \
    --use-bbox \
    --mask-prompt "${MASK_PROMPT}" \
    --batch-size "${BATCH_SIZE}" \
    --device "${DEVICE}"

uv run python "${EXPERIMENT_DIR}/visualize_overlays.py" \
    --data-root "${DATA_ROOT}" \
    --dataset "${DATASET}" \
    --mask-prompt "${MASK_PROMPT}" \
    --output-dir "${ARTIFACTS_DIR}/overlays"

# Analyze results (uses opencode or claude if available)
if [[ -x "${ANALYSIS_SCRIPT}" ]]; then
    "${ANALYSIS_SCRIPT}" "${EXPERIMENT_DIR}" "${ARTIFACTS_DIR}"
else
    echo "Analysis script not executable: ${ANALYSIS_SCRIPT}"
fi

echo "End time: $(date)"
