#!/bin/bash
#SBATCH --job-name=uv_map_turtles
#SBATCH --account=coc
#SBATCH --partition=ice-gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=2:00:00
#SBATCH --output=/home/hice1/devangelista8/animalclef-2026/users/dante/uv-mapping-seaturtle/logs/pipeline-%j.out
#SBATCH --error=/home/hice1/devangelista8/animalclef-2026/users/dante/uv-mapping-seaturtle/logs/pipeline-%j.err

# Exit on error
set -e

# --- 1. DEFINE PATHS ---
PROJ_DIR="/home/hice1/devangelista8/animalclef-2026/users/dante/uv-mapping-seaturtle"
SCRATCH_DIR="/home/hice1/devangelista8/scratch"
DATA_DIR="$SCRATCH_DIR/animal-clef-2026"

# Ensure log directory exists
mkdir -p $PROJ_DIR/logs
cd $PROJ_DIR

# --- 2. QUOTA PROTECTION (CRITICAL FOR ICE) ---
# Move all large downloads (Models and Cache) to scratch
mkdir -p $SCRATCH_DIR/.cache/huggingface
mkdir -p $SCRATCH_DIR/.cache/torch
export HF_HOME=$SCRATCH_DIR/.cache/huggingface
export TORCH_HOME=$SCRATCH_DIR/.cache/torch
export KAGGLE_CONFIG_DIR="/home/hice1/devangelista8/.kaggle"

# --- 3. ENVIRONMENT SETUP ---
module purge
module load anaconda3

# --- 4. DATA DOWNLOAD (Kaggle) ---
# Only downloads if the directory is missing or empty
if [ ! -d "$DATA_DIR" ] || [ -z "$(ls -A $DATA_DIR)" ]; then
    echo "Data not found in scratch. Starting download..."
    mkdir -p $DATA_DIR
    cd $DATA_DIR
    
    # Ensure Kaggle CLI is available
    pip install --user kaggle
    
    ~/.local/bin/kaggle competitions download -c animal-clef-2026
    echo "Unzipping dataset..."
    unzip -q animal-clef-2026.zip && rm animal-clef-2026.zip
    
    cd $PROJ_DIR
else
    echo "Dataset already exists in $DATA_DIR. Skipping download."
fi

# --- 5. RUN UV MAPPING ---
echo "Starting UV Mapping execution..."

# Using uv run to manage dependencies from your pyproject.toml
uv run python uv_map_turtles.py \
    --root-dir $DATA_DIR \
    --output-dir ./uv_results \
    --n-images 500 \
    --split train

echo "Pipeline finished successfully at $(date)"