#!/bin/bash
#SBATCH --job-name=setup-fauna
#SBATCH --account=paceship-dsgt_clef2026
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --gres=gpu:1
#SBATCH --time=2:00:00
#SBATCH --partition=gpu-v100
#SBATCH --qos=embers
#SBATCH --output=/storage/home/hcoda1/4/spalamari3/scratch/AnimalCLEF2026/lynx_logs/setup-fauna-%j.out
#SBATCH --error=/storage/home/hcoda1/4/spalamari3/scratch/AnimalCLEF2026/lynx_logs/setup-fauna-%j.err

# One-time setup: download Fauna checkpoint + tets, install nvdiffrast + pytorch3d
set -euo pipefail

SCRATCH_DIR="/storage/home/hcoda1/4/spalamari3/scratch/AnimalCLEF2026"
REPO_ROOT="/storage/home/hcoda1/4/spalamari3/dsgt-arc/animalclef-2026"
FAUNA_ROOT="${REPO_ROOT}/vendor/3DAnimals"
VENV="${SCRATCH_DIR}/.venv"
LOG_DIR="${SCRATCH_DIR}/lynx_logs"

mkdir -p "$LOG_DIR"

echo "=============================================="
echo "  Fauna3D Setup"
echo "=============================================="
hostname
date
nvidia-smi
echo ""

# ── Environment ───────────────────────────────────────────────────────────────
module purge
module load python/3.11
module load cuda/12.6.1

source "$VENV/bin/activate"
pip install --upgrade pip -q

echo "Python: $(which python)"
echo "Fauna root: $FAUNA_ROOT"
echo ""

# ── 1. Download Fauna checkpoint (to scratch, symlink from vendor) ────────────
echo "=== Step 1: Fauna Checkpoint ==="
CHECKPOINT_SCRATCH="${SCRATCH_DIR}/fauna_model"
CHECKPOINT_FILE="${CHECKPOINT_SCRATCH}/pretrained_fauna/pretrained_fauna.pth"
CHECKPOINT_LINK="${FAUNA_ROOT}/results/fauna/pretrained_fauna"

if [ -f "$CHECKPOINT_FILE" ]; then
    echo "Checkpoint already exists: $CHECKPOINT_FILE"
else
    mkdir -p "$CHECKPOINT_SCRATCH"
    cd "$CHECKPOINT_SCRATCH"

    if [ ! -f "pretrained_fauna.zip" ]; then
        echo "Downloading pretrained Fauna model..."
        wget -q --show-progress https://download.cs.stanford.edu/viscam/3DAnimals/models/fauna/pretrained_fauna.zip
    fi

    echo "Extracting..."
    unzip -q -o pretrained_fauna.zip

    if [ -f "$CHECKPOINT_FILE" ]; then
        echo "Checkpoint downloaded OK"
        rm -f pretrained_fauna.zip
    else
        echo "ERROR: Checkpoint not found after extraction"
        ls -laR
        exit 1
    fi
fi

# Symlink from vendor location so Fauna code finds it
mkdir -p "${FAUNA_ROOT}/results/fauna"
if [ ! -L "$CHECKPOINT_LINK" ] && [ ! -d "$CHECKPOINT_LINK" ]; then
    ln -s "${CHECKPOINT_SCRATCH}/pretrained_fauna" "$CHECKPOINT_LINK"
    echo "Symlinked checkpoint to $CHECKPOINT_LINK"
fi

# ── 2. Download tetrahedral grids (to scratch, symlink) ──────────────────────
echo ""
echo "=== Step 2: Tetrahedral Grids ==="
TETS_SCRATCH="${SCRATCH_DIR}/fauna_tets"
TETS_DIR="${FAUNA_ROOT}/data/tets"

if [ -f "${TETS_SCRATCH}/128_tets.npz" ]; then
    echo "Tets already downloaded"
else
    mkdir -p "$TETS_SCRATCH"
    cd "$TETS_SCRATCH"
    echo "Downloading tetrahedral grids..."
    wget -q --show-progress https://download.cs.stanford.edu/viscam/3DAnimals/data/tets/tets.zip
    unzip -q -o tets.zip
    rm -f tets.zip
    echo "Tets downloaded OK"
fi

# Symlink tets data files into vendor dir
for f in "${TETS_SCRATCH}"/*.npz; do
    base=$(basename "$f")
    if [ ! -f "${TETS_DIR}/${base}" ]; then
        ln -s "$f" "${TETS_DIR}/${base}"
        echo "Symlinked ${base}"
    fi
done

# ── 3. Install Fauna dependencies ────────────────────────────────────────────
echo ""
echo "=== Step 3: Install CUDA Extensions ==="

# Ensure build tools are present
pip install wheel setuptools ninja -q

# Hydra + OmegaConf (for Fauna config loading) + Fauna runtime deps
pip install hydra-core omegaconf einops imageio wandb -q

# Set CUDA_HOME so nvdiffrast/pytorch3d find nvcc (must match PyTorch's CUDA 12.8)
export CUDA_HOME="$(dirname $(dirname $(which nvcc)))"
echo "CUDA_HOME=$CUDA_HOME"
echo "nvcc: $(nvcc --version 2>&1 | grep release)"

# nvdiffrast (CUDA differentiable rasterizer)
echo "Installing nvdiffrast..."
pip install --no-build-isolation git+https://github.com/NVlabs/nvdiffrast

# pytorch3d
echo "Installing pytorch3d..."
pip install --no-build-isolation git+https://github.com/facebookresearch/pytorch3d.git

# ── 4. Verify ────────────────────────────────────────────────────────────────
echo ""
echo "=== Step 4: Verification ==="

python -c "
import nvdiffrast.torch as dr
ctx = dr.RasterizeCudaContext()
print('nvdiffrast OK - CUDA context created')
"

python -c "
import sys
sys.path.insert(0, '${FAUNA_ROOT}')
from model import build_model
print('Fauna model import OK')
"

echo ""
echo "=== Fauna3D setup complete ==="
date
