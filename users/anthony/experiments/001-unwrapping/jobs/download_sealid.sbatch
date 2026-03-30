#!/bin/bash
#SBATCH --job-name=001-download
#SBATCH --account=paceship-clef2026_animalclef
#SBATCH -N1 -n1 --cpus-per-task=4 --mem-per-cpu=4G
#SBATCH -t60 -qembers
#SBATCH --output=logs/slurm-download-%j.out

set -e

echo "Job ID: $SLURM_JOB_ID | Node: $SLURM_NODELIST | Start: $(date)"

# Setup environment for PACE cluster
scratch_dir=$(realpath ~/scratch/animalclef-2026)
mkdir -p $scratch_dir

export UV_PROJECT_ENVIRONMENT=${TMPDIR}/${SLURM_JOB_ID}/.venv
export UV_LINK_MODE=copy

cd /storage/home/hcoda1/8/amiyaguchi3/arc/animalclef-2026/users/anthony/experiments/001-unwrapping

# Load token from .env
set -a
source .env
set +a

echo "Installing dependencies..."
uv sync

echo "Downloading SealID dataset..."
uv run python -c "
import os
from wildlife_datasets import datasets
url = os.environ['SEALID_DOWNLOAD_URL']
root = os.path.expanduser('~/scratch/animalclef-2026/data/SealID')
print(f'Downloading to: {root}')
datasets.SealID.get_data(root, url=url)
print('Download complete!')
"

echo "Verifying dataset..."
ls -la ~/scratch/animalclef-2026/data/SealID/

echo "End: $(date)"
