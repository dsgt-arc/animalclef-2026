#!/bin/bash
#SBATCH --job-name=animalclef-merge
#SBATCH --account=paceship-clef2026_animalclef
#SBATCH -N1 -n1 --cpus-per-task=2 --mem-per-cpu=4G
#SBATCH -p cpu-medium
#SBATCH -t30 -qinferno
#SBATCH --output=logs/animalclef-%x-%j.out

# Concatenate the four per-species submissions into the final submission.csv.
# No GPU needed; runs in under a minute once each species' artifacts exist.
#
# Usage: sbatch jobs/run-merge.sbatch

set -eu

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
mkdir -p logs

DATA_DIR=$(realpath ~/scratch/animalclef-2026/data/animal-clef-2026)
ARTIFACTS_DIR="${ARTIFACTS_DIR:-$(realpath ~/scratch/animalclef-2026/artifacts/pipeline)}"

export UV_PROJECT_ENVIRONMENT="${TMPDIR}/${SLURM_JOB_ID}/.venv"
export UV_LINK_MODE=copy

echo "Merging per-species submissions from $ARTIFACTS_DIR ..."
uv sync

uv run animalclef merge \
    --data-root "$DATA_DIR" \
    --artifact-root "$ARTIFACTS_DIR" \
    --workers 2

echo ""
echo "Final: $ARTIFACTS_DIR/submission.csv"
ls -lh "$ARTIFACTS_DIR/submission.csv" || true
