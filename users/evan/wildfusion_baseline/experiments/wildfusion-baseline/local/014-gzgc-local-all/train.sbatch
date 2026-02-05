#!/bin/bash
#SBATCH --job-name=014-gzgc-local-all
#SBATCH --output=experiments/wildfusion-baseline/local/014-gzgc-local-all/artifacts/slurm-014-gzgc-local-all-%j.out
#SBATCH --error=experiments/wildfusion-baseline/local/014-gzgc-local-all/artifacts/slurm-014-gzgc-local-all-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G
#SBATCH --time=72:00:00
#SBATCH --partition=b.q

# Exit on error
set -e

# Print job info
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start time: $(date)"
echo "Working directory: $(pwd)"

# Navigate to repo root
cd /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline

# Sync environment (adjust as needed)
uv sync

# Artifacts directory
EXPERIMENT_DIR="/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline/experiments/wildfusion-baseline/local/014-gzgc-local-all"
ARTIFACTS_DIR="${EXPERIMENT_DIR}/artifacts"
ANALYSIS_SCRIPT="/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline/experiments/_analyze_experiment.sh"
mkdir -p "${ARTIFACTS_DIR}"

# Configuration
DATASET="gzgc"
USE_BBOX="--use-bbox"
PRIORITY="megadescriptor-l-384"  # Swap to dinov2-vitl14 for the DINOv2 row
CALIBRATION="isotonic"
TUNED_MU_PATH=""  # Optional: set to tune-mu JSON path

COMMON_ARGS="--data-root ~/scratch/animalclef --dataset ${DATASET} ${USE_BBOX} \
    --calibration ${CALIBRATION} --k 1 --budget 300 --batch-size 32 --mu 0.5 \
    --train-ratio 0.8 --val-ratio-of-test 0.5 --seed 0"

TUNED_ARG=""
if [[ -n "${TUNED_MU_PATH}" ]]; then
    TUNED_ARG="--tuned-mu ${TUNED_MU_PATH}"
fi

LOCAL_LABEL="all-lightglue"
CALIBRATED="${PRIORITY},superpoint-lightglue,disk-lightglue,aliked-lightglue"

echo "Running local column: ${LOCAL_LABEL}"
uv run python -m wildfusion_baseline fusion \
    --priority "${PRIORITY}" \
    --calibrated "${CALIBRATED}" \
    --artifacts-dir "${ARTIFACTS_DIR}" \
    ${COMMON_ARGS} ${TUNED_ARG}

# Analyze results (uses opencode or claude if available)
if [[ -x "${ANALYSIS_SCRIPT}" ]]; then
    "${ANALYSIS_SCRIPT}" "${EXPERIMENT_DIR}" "${ARTIFACTS_DIR}"
else
    echo "Analysis script not executable: ${ANALYSIS_SCRIPT}"
fi

echo "End time: $(date)"
