#!/bin/bash
#SBATCH --job-name=wf-species
#SBATCH --account=paceship-dsgt_clef2026
#SBATCH -N1 -n1 --cpus-per-task=8 --mem-per-cpu=8G
#SBATCH --gres=gpu:1
#SBATCH -p gpu-rtx6000
#SBATCH -t240 -qembers
#SBATCH --output=logs/run-%x-%j.out

# Usage:
#   sbatch jobs/run-species.sbatch <species>
#
# Features are cached — re-runs skip completed stages.
#
# Submit one job per species:
#   for sp in LynxID2025 SalamanderID2025 SeaTurtleID2022 TexasHornedLizards; do
#     sbatch --job-name="wf-$sp" jobs/run-species.sbatch "$sp"
#   done
#
# After all complete, merge (no GPU needed):
#   uv run wf-run merge --data-root ~/scratch/animalclef-2026/data/animal-clef-2026
#
# Re-cluster with different threshold (no GPU needed, seconds):
#   uv run wf-run species LynxID2025 --data-root ~/scratch/animalclef-2026/data/animal-clef-2026 --threshold 0.3

set -eu

SPECIES="${1:?Usage: sbatch jobs/run-species.sbatch <species>}"

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"

echo "=============================================="
echo "Job: WildFusion — $SPECIES"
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
echo "Data dir: $DATA_DIR"
echo "Artifacts: $ARTIFACTS_DIR"
echo "HF cache: $HF_HOME"
echo "Venv: $UV_PROJECT_ENVIRONMENT"
echo ""

# Install dependencies
echo "Installing dependencies..."
uv sync
echo ""

# Run pipeline for this species
# --workers matches cpus-per-task: GPU tasks serialize via resource lock,
# CPU tasks (calibration, fusion, clustering) run in parallel.
echo "=== Running WildFusion: $SPECIES ==="
uv run wf-run species "$SPECIES" --data-root "$DATA_DIR" --artifact-root "$ARTIFACTS_DIR" \
    --num-shards 10 --workers "${SLURM_CPUS_PER_TASK:-8}"

echo ""
echo "=== Complete: $SPECIES ==="
date

echo ""
echo "Outputs:"
ls -lhR "$ARTIFACTS_DIR/$SPECIES/" 2>/dev/null || echo "  (no artifacts found)"
