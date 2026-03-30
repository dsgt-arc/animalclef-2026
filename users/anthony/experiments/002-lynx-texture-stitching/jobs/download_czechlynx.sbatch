#!/bin/bash
#SBATCH --job-name=dl-czechlynx
#SBATCH --account=paceship-clef2026_animalclef
#SBATCH -N1 -n1 --cpus-per-task=4 --mem-per-cpu=12G
#SBATCH -p inferno
#SBATCH -t60
#SBATCH --output=logs/download-%j.out

# Usage: sbatch jobs/download_czechlynx.sbatch
#
# Downloads CzechLynx dataset from Kaggle
# Requires KAGGLE_USERNAME and KAGGLE_KEY environment variables or ~/.kaggle/kaggle.json

set -eu

cd ${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}

echo "=============================================="
echo "Job: Download CzechLynx Dataset"
echo "=============================================="
hostname
date
echo ""

# Setup paths
scratch_dir=$(realpath ~/scratch/animalclef-2026)
data_dir="${scratch_dir}/data/czechlynx"

# Install venv to TMPDIR (NVMe) for fast I/O during job
export UV_PROJECT_ENVIRONMENT="${TMPDIR}/.venv"
export UV_LINK_MODE=copy

echo "Data directory: $data_dir"
echo "Venv: $UV_PROJECT_ENVIRONMENT"
echo ""

# Check if already downloaded
if [ -f "${data_dir}/metadata.csv" ]; then
    echo "Dataset already exists at ${data_dir}"
    echo "To re-download, remove the directory first"
    ls -la "$data_dir" | head -20
    exit 0
fi

# Install dependencies
echo "Installing dependencies..."
uv sync

# Check Kaggle credentials
if [ ! -f ~/.kaggle/kaggle.json ] && [ -z "${KAGGLE_USERNAME:-}" ]; then
    echo "ERROR: Kaggle credentials not found."
    echo "Either create ~/.kaggle/kaggle.json or set KAGGLE_USERNAME and KAGGLE_KEY"
    exit 1
fi

# Create data directory
mkdir -p "$data_dir"

# Download dataset using kaggle CLI
echo ""
echo "Downloading CzechLynx from Kaggle..."
cd "$data_dir"
uv run kaggle datasets download -d picekl/czechlynx --unzip

echo ""
echo "Verifying download..."
if [ -f "metadata.csv" ]; then
    echo "metadata.csv found"
    wc -l metadata.csv
else
    echo "ERROR: metadata.csv not found after download"
    ls -la
    exit 1
fi

echo ""
echo "=== Download Complete ==="
date
echo ""
echo "Dataset location: $data_dir"
ls -la "$data_dir" | head -20
du -sh "$data_dir"
