#!/bin/bash
#SBATCH --job-name=turtle-script
#SBATCH --output=logs/script-%j.out
#SBATCH --error=logs/script-%j.err
#SBATCH --time=00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:rtx_6000:1
#SBATCH -p gpu-rtx6000
#SBATCH -q inferno
#SBATCH --account=paceship-clef2026_animalclef

# Generic script runner using the persistent venv.
# Usage: sbatch jobs/run-script.sbatch scripts/my_script.py [args...]

set -euo pipefail

VENV="$HOME/scratch/animalclef-2026/.venv-turtle-reid"
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

"$VENV/bin/python" "$@"
