#!/bin/bash
#SBATCH --job-name=salamander-matcher
#SBATCH --account=coc
#SBATCH --partition=ice-gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --output=/home/hice1/devangelista8/animalclef-2026/users/dante/salamander-point-matcher/logs/salamander-matcher-%j.out
#SBATCH --error=/home/hice1/devangelista8/animalclef-2026/users/dante/salamander-point-matcher/logs/salamander-matcher-%j.err

# Exit on error
set -e

# --- 1. DEFINE PATHS ---
PROJ_DIR="/home/hice1/devangelista8/animalclef-2026/users/dante/salamander-point-matcher"
LOG_DIR="$PROJ_DIR/logs"
MAMBA_DIR="$PROJ_DIR/MambaGlue"

# Ensure directories exist
mkdir -p "$LOG_DIR"

# Move to the project directory where pyproject.toml and the script live
cd "$PROJ_DIR"

# --- 2. ENVIRONMENT SETUP ---
module purge
module load anaconda3
export PATH="$HOME/.local/bin:$PATH"

# Verify MambaGlue exists before running
if [ ! -d "$MAMBA_DIR" ]; then
    echo "Error: MambaGlue directory not found at $MAMBA_DIR"
    echo "Please run: git clone https://github.com/url-kaist/MambaGlue.git in your project folder."
    exit 1
fi

# --- 3. RUN MATCHING SCRIPT ---
# We use 'uv run' to ensure the dependencies in your pyproject.toml are used
echo "Starting Salamander Point Matching Job at $(date)"

uv run python salamander_matcher.py

echo "Job completed at $(date)"