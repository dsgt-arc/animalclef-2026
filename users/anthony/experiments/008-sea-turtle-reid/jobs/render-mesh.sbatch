#!/bin/bash
#SBATCH --job-name=render-mesh
#SBATCH --account=paceship-clef2026_animalclef
#SBATCH --partition=cpu-small
#SBATCH --time=00:10:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=users/anthony/experiments/008-sea-turtle-reid/logs/render-mesh-%j.out
#SBATCH --error=users/anthony/experiments/008-sea-turtle-reid/logs/render-mesh-%j.err

cd /storage/project/ps-dsgt_clef2026-0/amiyaguchi3/animalclef-2026

VENV="$HOME/scratch/animalclef-2026/.venv-turtle-reid"
"${VENV}/bin/python" users/anthony/experiments/008-sea-turtle-reid/scripts/render_canonical_mesh.py
