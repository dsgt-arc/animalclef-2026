#!/bin/bash
#SBATCH --job-name=002-gzgc-local-locals
#SBATCH --output=artifacts/slurm-002-gzgc-local-locals-%j.out
#SBATCH --error=artifacts/slurm-002-gzgc-local-locals-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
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

# Navigate to repo root
cd /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline

# Sync environment (adjust as needed)
uv sync

# Artifacts directory
EXPERIMENT_DIR="/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline/experiments/wildfusion-baseline/local/002-gzgc-local-locals"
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
    --calibration ${CALIBRATION} --k 1 --budget 300 --mu 0.5 \
    --train-ratio 0.8 --val-ratio-of-test 0.5 --seed 0"

TUNED_ARG=""
if [[ -n "${TUNED_MU_PATH}" ]]; then
    TUNED_ARG="--tuned-mu ${TUNED_MU_PATH}"
fi

run_column() {
    local label="$1"
    local calibrated="$2"
    echo "Running local column: ${label}"
    uv run python -m wildfusion_baseline fusion \
        --priority "${PRIORITY}" \
        --calibrated "${calibrated}" \
        --artifacts-dir "${ARTIFACTS_DIR}" \
        ${COMMON_ARGS} ${TUNED_ARG}
}

# Column: None (global-only)
run_column "none" "${PRIORITY}"

# Columns: LG-DISK / LG-SP / LG-ALIKED / LoFTR / all
run_column "lg-disk" "${PRIORITY},disk-lightglue"
run_column "lg-sp" "${PRIORITY},superpoint-lightglue"
run_column "lg-aliked" "${PRIORITY},aliked-lightglue"
run_column "loftr" "${PRIORITY},loftr"
run_column "all" "${PRIORITY},superpoint-lightglue,disk-lightglue,aliked-lightglue,loftr"

# Analyze results (uses opencode or claude if available)
if [[ -x "${ANALYSIS_SCRIPT}" ]]; then
    "${ANALYSIS_SCRIPT}" "${EXPERIMENT_DIR}" "${ARTIFACTS_DIR}"
else
    echo "Analysis script not executable: ${ANALYSIS_SCRIPT}"
fi

echo "End time: $(date)"
