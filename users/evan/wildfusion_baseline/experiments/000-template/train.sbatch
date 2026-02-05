#!/bin/bash
#SBATCH --job-name=000-template
#SBATCH --output=artifacts/slurm-000-template-%j.out
#SBATCH --error=artifacts/slurm-000-template-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G
#SBATCH --time=6:00:00
#SBATCH --partition=b.q

# Exit on error
set -e

# Print job info
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start time: $(date)"
echo "Working directory: $(pwd)"

# Navigate to project root
cd /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline

# Sync environment (adjust as needed)
uv sync

# Artifacts directory (update when copying template)
EXPERIMENT_DIR="/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline/experiments/000-template"
ARTIFACTS_DIR="${EXPERIMENT_DIR}/artifacts"
ANALYSIS_SCRIPT="/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline/experiments/_analyze_experiment.sh"
mkdir -p "${ARTIFACTS_DIR}"

# Run baseline (update flags to match config.yaml)
uv run python -m wildfusion_baseline knn \
    --data-root ~/scratch/animalclef \
    --artifacts-dir "${ARTIFACTS_DIR}" \
    --dataset gzgc \
    --use-bbox \
    --extractor megadescriptor-l-384 --similarity cosine --calibration isotonic \
    --k 1 --train-ratio 0.8 --val-ratio-of-test 0.5 --seed 0 \
    --max-identities 50 --max-images 10

# Analyze results (uses opencode or claude if available)
if [[ -x "${ANALYSIS_SCRIPT}" ]]; then
    "${ANALYSIS_SCRIPT}" "${EXPERIMENT_DIR}" "${ARTIFACTS_DIR}"
else
    echo "Analysis script not executable: ${ANALYSIS_SCRIPT}"
fi

echo "End time: $(date)"
