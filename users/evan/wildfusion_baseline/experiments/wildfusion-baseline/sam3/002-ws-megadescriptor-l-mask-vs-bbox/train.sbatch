#!/bin/bash
#SBATCH --job-name=002-ws-sam3-mask-vs-bbox
#SBATCH --output=/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/artifacts/slurm-002-ws-sam3-mask-vs-bbox-%j.out
#SBATCH --error=/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox/artifacts/slurm-002-ws-sam3-mask-vs-bbox-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=30:00:00
#SBATCH --partition=b.q

set -e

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
if [[ -z "${HUGGINGFACE_HUB_TOKEN:-}" ]]; then
    if [[ -f "${HOME}/.cache/huggingface/token" ]]; then
        export HUGGINGFACE_HUB_TOKEN="$(cat "${HOME}/.cache/huggingface/token")"
    elif [[ -f "${HOME}/.huggingface/token" ]]; then
        export HUGGINGFACE_HUB_TOKEN="$(cat "${HOME}/.huggingface/token")"
    fi
fi
if [[ -n "${HUGGINGFACE_HUB_TOKEN:-}" && -z "${HF_TOKEN:-}" ]]; then
    export HF_TOKEN="${HUGGINGFACE_HUB_TOKEN}"
fi

# Print job info
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start time: $(date)"
echo "Working directory: $(pwd)"

# Navigate to repo root
cd /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline

# Sync environment (adjust as needed)
uv sync --frozen

# Artifacts directory
EXPERIMENT_DIR="/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline/experiments/wildfusion-baseline/sam3/002-ws-megadescriptor-l-mask-vs-bbox"
ARTIFACTS_DIR="${EXPERIMENT_DIR}/artifacts"
ANALYSIS_SCRIPT="/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline/experiments/_analyze_experiment.sh"
mkdir -p "${ARTIFACTS_DIR}"

# Configuration
DATA_ROOT="${HOME}/scratch/animalclef"
DATASET="whaleshark"
EXTRACTOR="megadescriptor-l-384"
SIMILARITY="cosine"
CALIBRATION="isotonic"
K=1
MU=0.45
TRAIN_RATIO=0.8
VAL_RATIO_OF_TEST=0.5
SEED=0
NUM_WORKERS=8

run_knn() {
    local label="$1"
    shift

    echo "Running ${label}"
    uv run python -m wildfusion_baseline knn \
        --data-root "${DATA_ROOT}" \
        --dataset "${DATASET}" \
        --use-bbox \
        --extractor "${EXTRACTOR}" \
        --similarity "${SIMILARITY}" \
        --calibration "${CALIBRATION}" \
        --k "${K}" \
        --mu "${MU}" \
        --train-ratio "${TRAIN_RATIO}" --val-ratio-of-test "${VAL_RATIO_OF_TEST}" --seed "${SEED}" \
        --num-workers "${NUM_WORKERS}" \
        --artifacts-dir "${ARTIFACTS_DIR}" \
        "$@"
}

run_knn "bbox-only"
run_knn "bbox+sam3-mask" --mask-source sam3 --mask-mode mask --mask-prompt auto
run_knn "bbox+sam3-mask-crop" --mask-source sam3 --mask-mode mask-crop --mask-prompt auto

# Analyze results (uses opencode or claude if available)
if [[ -x "${ANALYSIS_SCRIPT}" ]]; then
    "${ANALYSIS_SCRIPT}" "${EXPERIMENT_DIR}" "${ARTIFACTS_DIR}"
else
    echo "Analysis script not executable: ${ANALYSIS_SCRIPT}"
fi

echo "End time: $(date)"
