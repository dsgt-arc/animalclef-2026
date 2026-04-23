#!/bin/bash
#SBATCH --job-name=thl_classify
#SBATCH --account=coc
#SBATCH --partition=ice-gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=/home/hice1/devangelista8/animalclef-2026/users/dante/thl_classifier/logs/thl_classify-%j.out
#SBATCH --error=/home/hice1/devangelista8/animalclef-2026/users/dante/thl_classifier/logs/thl_classify-%j.err

# Exit on error
set -e

# --- 1. DEFINE PATHS ---
PROJ_DIR="/home/hice1/devangelista8/animalclef-2026/users/dante/thl_classifier"
LOG_DIR="$PROJ_DIR/logs"

# Ensure log directory exists
mkdir -p "$LOG_DIR"

# Move to the project directory where pyproject.toml and the script live
cd "$PROJ_DIR"

# --- 2. ENVIRONMENT SETUP ---
# In a PACE script, it's safe to clear the modules and start fresh
module purge
module load anaconda3
export PATH="$HOME/.local/bin:$PATH"

# --- 3. RUN CLASSIFICATION SCRIPT ---
# We use 'uv run' to automatically handle dependencies defined in pyproject.toml
echo "Starting Lizard Classification Job at $(date)"

uv run python thl_classifier.py

echo "Job completed at $(date)"