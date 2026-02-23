#!/bin/bash
#SBATCH --job-name=005-ws-local-lg-sp
#SBATCH --output=artifacts/slurm-005-ws-local-lg-sp-%j.out
#SBATCH --error=artifacts/slurm-005-ws-local-lg-sp-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=30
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

python /projects/esmit61/animalclef-2026/users/evan/wildfusion_baseline/scripts/animalclef-2025-winner.py

