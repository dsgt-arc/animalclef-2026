#!/bin/bash
#SBATCH --job-name=ac2026_%x
#SBATCH --account=paceship-dsgt_clef2026
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --gres=gpu:1
#SBATCH --time=4:00:00
#SBATCH --partition=gpu-v100
#SBATCH --qos=embers
#SBATCH --output=/storage/home/hcoda1/4/spalamari3/dsgt-arc/animalclef-2026/users/snigdha/animalclef2026/slurm/logs/%x-%j.out
#SBATCH --error=/storage/home/hcoda1/4/spalamari3/dsgt-arc/animalclef-2026/users/snigdha/animalclef2026/slurm/logs/%x-%j.err

set -euo pipefail

# ── Paths ─────────────────────────────────────────────────────────────────────
CODE_DIR="/storage/home/hcoda1/4/spalamari3/dsgt-arc/animalclef-2026/users/snigdha/animalclef2026"
SCRATCH_DIR="/storage/home/hcoda1/4/spalamari3/scratch/AnimalCLEF2026"
VENV="${SCRATCH_DIR}/.venv"

# Single experiment passed via --export=EXPERIMENTS=EX when submitting
# Defaults to E0 if not set
EXPS="${EXPERIMENTS:-E0}"

LOG_DIR="${CODE_DIR}/slurm/logs"
mkdir -p "$LOG_DIR"
mkdir -p "${CODE_DIR}/results/embedding_cache"
mkdir -p "${CODE_DIR}/results/${EXPS}/plots"

# ── Environment ───────────────────────────────────────────────────────────────
module purge
module load python/3.11
module load cuda/12.9.1

# Use venv on scratch (faster I/O for large packages)
if [ ! -d "$VENV" ]; then
    echo "[setup] Creating venv at $VENV"
    python -m venv "$VENV"
fi
source "$VENV/bin/activate"
pip install --upgrade pip -q
pip install -r "${CODE_DIR}/requirements.txt" -q

echo "Python: $(which python)"
echo "PyTorch: $(python -c 'import torch; print(torch.__version__, torch.cuda.is_available())')"

# ── Run experiments ────────────────────────────────────────────────────────────
cd "$CODE_DIR"

echo "Running experiments: $EXPS"

python src/run_experiments.py \
    --data-dir  "$SCRATCH_DIR" \
    --metadata  metadata.csv \
    --out-csv   "results/${EXPS}/experiment_results.csv" \
    --cache-dir results/embedding_cache \
    --experiments $EXPS \
    --device    cuda \
    --batch-size 32 \
    --n-outer-folds 5

echo "Generating plots..."
python src/plot_results.py \
    --results "results/${EXPS}/experiment_results.csv" \
    --out-dir "results/${EXPS}/plots"

echo "Done. Results in ${CODE_DIR}/results/"
