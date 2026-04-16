#!/bin/bash
#SBATCH --job-name=animalclef-species
#SBATCH --account=paceship-clef2026_animalclef
#SBATCH -N1 -n1 --cpus-per-task=8 --mem-per-cpu=8G
#SBATCH --gres=gpu:1
#SBATCH -p gpu-rtx6000
#SBATCH -t480 -qinferno
#SBATCH --output=logs/animalclef-%x-%j.out

# Run the per-species AnimalCLEF 2026 pipeline under sbatch.
#
# Usage:
#   sbatch jobs/run-species.sbatch <species>
#
# Luigi output files are the cache — rerunning skips completed stages.
# Submit one job per species; they can run in parallel on different nodes:
#   for sp in LynxID2025 SalamanderID2025 SeaTurtleID2022 TexasHornedLizards; do
#     sbatch --job-name="ac-$sp" jobs/run-species.sbatch "$sp"
#   done
#
# After all complete, merge (no GPU needed):
#   uv run animalclef merge --data-root ~/scratch/animalclef-2026/data/animal-clef-2026

set -eu

SPECIES="${1:?Usage: sbatch jobs/run-species.sbatch <species>}"

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
mkdir -p logs

echo "=============================================="
echo "Job: animalclef — $SPECIES"
echo "=============================================="
hostname
date
nvidia-smi
echo ""

DATA_DIR=$(realpath ~/scratch/animalclef-2026/data/animal-clef-2026)
ARTIFACTS_DIR="${ARTIFACTS_DIR:-$(realpath ~/scratch/animalclef-2026/artifacts/pipeline)}"
mkdir -p "$ARTIFACTS_DIR"

export HF_HOME=$(realpath ~/scratch/animalclef-2026/.cache/huggingface)
export TORCH_HOME=$(realpath ~/scratch/animalclef-2026/.cache/torch)
mkdir -p "$HF_HOME" "$TORCH_HOME"

# Ephemeral venv on NVMe for fast I/O during the job.
export UV_PROJECT_ENVIRONMENT="${TMPDIR}/${SLURM_JOB_ID}/.venv"
export UV_LINK_MODE=copy

module load cuda/12.6.1

echo "Species:   $SPECIES"
echo "Data dir:  $DATA_DIR"
echo "Artifacts: $ARTIFACTS_DIR"
echo "HF cache:  $HF_HOME"
echo "Venv:      $UV_PROJECT_ENVIRONMENT"
echo ""

echo "Installing dependencies (CPU+GPU extras)..."
uv sync --extra gpu
echo ""

echo "=== Running pipeline: $SPECIES ==="
# GPU tasks serialize via Luigi resources lock; CPU tasks can overlap.
uv run animalclef species "$SPECIES" \
    --data-root "$DATA_DIR" \
    --artifact-root "$ARTIFACTS_DIR" \
    --workers "${SLURM_CPUS_PER_TASK:-8}"

echo ""
echo "=== Complete: $SPECIES ==="
date

echo ""
echo "Outputs:"
ls -lhR "$ARTIFACTS_DIR/$SPECIES/" 2>/dev/null || echo "  (no artifacts found)"
