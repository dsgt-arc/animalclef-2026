#!/bin/bash
#SBATCH --job-name=wf-shards
#SBATCH --account=paceship-clef2026_animalclef
#SBATCH -N1 -n1 --cpus-per-task=4 --mem-per-cpu=8G
#SBATCH --gres=gpu:1
#SBATCH -p gpu-rtx6000
#SBATCH -t360 -qinferno
#SBATCH --output=logs/shard-%x-%A_%a.out
#SBATCH --array=0-9

# Usage:
#   # Phase 1: extract features + calibrate (run once, ~30 min)
#   PREP=$(sbatch --parsable jobs/run-species.sbatch LynxID2025)
#
#   # Phase 2: fan out LightGlue shards across 10 GPUs (~1-2 hr each)
#   sbatch --dependency=afterok:$PREP jobs/run-shards.sbatch LynxID2025
#
#   # Phase 3: assemble + cluster (CPU-only, seconds)
#   uv run wf-run species LynxID2025 \
#     --data-root ~/scratch/animalclef-2026/data/animal-clef-2026 \
#     --num-shards 10
#
# Each array task scores one shard (all 5 extractors) on its own GPU.
# If preempted, re-submit: completed shards are skipped automatically.

set -eu

SPECIES="${1:?Usage: sbatch jobs/run-shards.sbatch <species>}"
NUM_SHARDS="${SLURM_ARRAY_TASK_COUNT:-10}"
SHARD_INDEX="${SLURM_ARRAY_TASK_ID:?Must run as array job}"

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"

echo "=============================================="
echo "Job: WildFusion shard — $SPECIES [$SHARD_INDEX/$NUM_SHARDS]"
echo "=============================================="
hostname
date
nvidia-smi
echo ""

# Setup paths
DATA_DIR=$(realpath ~/scratch/animalclef-2026/data/animal-clef-2026)
ARTIFACTS_DIR="artifacts"

# Model caches on scratch (not home)
export HF_HOME=$(realpath ~/scratch/animalclef-2026/.cache/huggingface)
export TORCH_HOME=$(realpath ~/scratch/animalclef-2026/.cache/torch)
mkdir -p "$HF_HOME" "$TORCH_HOME"

# Install venv to TMPDIR (NVMe) for fast I/O during job
export UV_PROJECT_ENVIRONMENT="${TMPDIR}/${SLURM_JOB_ID}/.venv"
export UV_LINK_MODE=copy

echo "Species: $SPECIES"
echo "Shard: $SHARD_INDEX of $NUM_SHARDS"
echo "Data dir: $DATA_DIR"
echo "Artifacts: $ARTIFACTS_DIR"
echo "Venv: $UV_PROJECT_ENVIRONMENT"
echo ""

# Install dependencies
echo "Installing dependencies..."
uv sync
echo ""

echo "=== Running shard $SHARD_INDEX ==="
uv run wf-run shard "$SPECIES" "$SHARD_INDEX" \
    --data-root "$DATA_DIR" --artifact-root "$ARTIFACTS_DIR" \
    --num-shards "$NUM_SHARDS" --workers "${SLURM_CPUS_PER_TASK:-4}"

echo ""
echo "=== Complete: $SPECIES shard $SHARD_INDEX ==="
date

echo ""
echo "Shard outputs:"
ls -lh "$ARTIFACTS_DIR/$SPECIES/similarity/shards/"*"s${SHARD_INDEX}of"* 2>/dev/null || echo "  (none)"
