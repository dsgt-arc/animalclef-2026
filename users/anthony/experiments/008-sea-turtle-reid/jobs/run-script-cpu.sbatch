#!/bin/bash
#SBATCH --job-name=turtle-script
#SBATCH --output=logs/script-cpu-%j.out
#SBATCH --error=logs/script-cpu-%j.err
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH -p cpu-small
#SBATCH -q inferno
#SBATCH --account=paceship-clef2026_animalclef

# CPU-only script runner.
# Usage: sbatch jobs/run-script-cpu.sbatch scripts/my_script.py [args...]

set -euo pipefail

VENV="$HOME/scratch/animalclef-2026/.venv-turtle-reid"
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

"$VENV/bin/python" "$@"
