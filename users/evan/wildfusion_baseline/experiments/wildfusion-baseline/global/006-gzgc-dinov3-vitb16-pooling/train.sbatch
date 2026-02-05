#!/bin/bash
#SBATCH --job-name=wf-glb-gzgc-dinov3
#SBATCH --output=artifacts/slurm-wf-glb-gzgc-dinov3-%j.out
#SBATCH --error=artifacts/slurm-wf-glb-gzgc-dinov3-%j.err
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=30:00:00
#SBATCH --partition=b.q

set -e

# Print job info
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start time: $(date)"
echo "Working directory: $(pwd)"

# Navigate to workspace root
cd /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline

# Sync environment (adjust as needed)
uv sync

# Config values
DATA_ROOT="${HOME}/scratch/animalclef2026"
DATASET="GiraffeZebraID"
EXTRACTOR="dinov3-vitb16"
SIMILARITY="cosine"
CALIBRATION="isotonic"
K=1
MU=0.45
TRAIN_RATIO=0.8
VAL_RATIO_OF_TEST=0.5
SEED=0
NUM_WORKERS=8
EXPERIMENT_DIR="/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline/experiments/wildfusion-baseline/global/006-gzgc-dinov3-vitb16-pooling"
ARTIFACTS_DIR="${EXPERIMENT_DIR}/artifacts"
ANALYSIS_SCRIPT="/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline/experiments/_analyze_experiment.sh"
mkdir -p "${ARTIFACTS_DIR}"

TOKEN_SOURCES=(auto cls cls-meanpatch cls-reg cls-reg-meanpatch patch-reg reg)
TOKEN_REDUCES=(avg max avgmax first)

run_knn() {
    local use_bbox="$1"
    local token_source="$2"
    local token_reduce="$3"
    local bbox_flag=()
    if [[ "${use_bbox}" == "true" ]]; then
        bbox_flag=(--use-bbox)
    fi

    local actual_source="${token_source}"

    echo "Running DINOv3-ViT-B/16 (use_bbox=${use_bbox}, token_source=${actual_source}, token_reduce=${token_reduce})"
    uv run python -m wildfusion_baseline knn \
        --data-root "${DATA_ROOT}" \
        --dataset "${DATASET}" \
        "${bbox_flag[@]}" \
        --extractor "${EXTRACTOR}" \
        --similarity "${SIMILARITY}" \
        --calibration "${CALIBRATION}" \
        --k "${K}" \
        --mu "${MU}" \
        --token-source "${actual_source}" \
        --token-reduce "${token_reduce}" \
        --train-ratio "${TRAIN_RATIO}" --val-ratio-of-test "${VAL_RATIO_OF_TEST}" --seed "${SEED}" \
        --num-workers "${NUM_WORKERS}" \
        --artifacts-dir "${ARTIFACTS_DIR}"
}

for USE_BBOX in false true; do
    run_knn "${USE_BBOX}" "auto" "auto"
    for TOKEN_SOURCE in "${TOKEN_SOURCES[@]}"; do
        if [[ "${TOKEN_SOURCE}" == "auto" ]]; then
            continue
        fi
        for TOKEN_REDUCE in "${TOKEN_REDUCES[@]}"; do
            run_knn "${USE_BBOX}" "${TOKEN_SOURCE}" "${TOKEN_REDUCE}"
        done
    done
done

# Analyze results (uses opencode or claude if available)
if [[ -x "${ANALYSIS_SCRIPT}" ]]; then
    "${ANALYSIS_SCRIPT}" "${EXPERIMENT_DIR}" "${ARTIFACTS_DIR}"
else
    echo "Analysis script not executable: ${ANALYSIS_SCRIPT}"
fi

echo "End time: $(date)"
