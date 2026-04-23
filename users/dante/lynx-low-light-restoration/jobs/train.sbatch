#!/bin/bash
#SBATCH --job-name=lynx-restoration
#SBATCH --account=coc
#SBATCH --partition=ice-gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --output=/home/hice1/devangelista8/animalclef-2026/users/dante/lynx-low-light-restoration/logs/restoration-%j.out
#SBATCH --error=/home/hice1/devangelista8/animalclef-2026/users/dante/lynx-low-light-restoration/logs/restoration-%j.err

# Exit on error
set -e

# --- 1. DEFINE PATHS ---
PROJ_DIR="/home/hice1/devangelista8/animalclef-2026/users/dante/lynx-low-light-restoration"

# Ensure log directory exists
mkdir -p "$PROJ_DIR/logs"
cd "$PROJ_DIR"

# --- 2. ENVIRONMENT SETUP ---
module purge
module load anaconda3
export PATH="$HOME/.local/bin:$PATH"

# --- 3. RUN RESTORATION SCRIPT ---
# Ensure the filename here matches your actual .py file
uv run python lynx_restoration.py