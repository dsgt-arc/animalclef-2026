#!/bin/bash
#SBATCH --job-name=wf-download
#SBATCH --account=paceship-clef2026_animalclef
#SBATCH -N1 -n1 --cpus-per-task=4 --mem-per-cpu=4G
#SBATCH -t30 -qembers
#SBATCH --output=logs/download-%j.out

# Usage:
#   sbatch jobs/download.sbatch
#
# Downloads AnimalCLEF2026 competition data to scratch.

set -eu

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"

echo "=============================================="
echo "Job: Download AnimalCLEF2026 Competition Data"
echo "=============================================="
hostname
date
echo ""

DATA_DIR=$(realpath ~/scratch/animalclef-2026/data/animal-clef-2026)
mkdir -p "$DATA_DIR"

echo "Downloading to: $DATA_DIR"

# Ensure kaggle CLI is available
export UV_PROJECT_ENVIRONMENT="${TMPDIR}/${SLURM_JOB_ID}/.venv"
export UV_LINK_MODE=copy
uv sync

# Download competition data
uv run kaggle competitions download -c animal-clef-2026 -p "$DATA_DIR"

# Unzip if needed
cd "$DATA_DIR"
for f in *.zip; do
    [ -f "$f" ] || continue
    echo "Unzipping $f..."
    unzip -o -q "$f"
    rm "$f"
done

echo ""
echo "=== Download Complete ==="
echo "Data directory: $DATA_DIR"
ls -lh "$DATA_DIR"
date
