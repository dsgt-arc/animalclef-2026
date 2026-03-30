#!/bin/bash
#SBATCH --job-name=001-eval-reid
#SBATCH --account=paceship-clef2026_animalclef
#SBATCH -N1 -n1 --cpus-per-task=4 --mem-per-cpu=8G
#SBATCH --gres=gpu:1
#SBATCH -t360 -qinferno
#SBATCH --output=logs/slurm-evaluate-%j.out

set -e

CONDITION="${CONDITION:-all}"

echo "Job ID: $SLURM_JOB_ID | Node: $SLURM_NODELIST | Start: $(date)"
echo "Condition: $CONDITION"

# Setup environment for PACE cluster
scratch_dir=$(realpath ~/scratch/animalclef-2026)
mkdir -p $scratch_dir

local_dir="${TMPDIR}/${SLURM_JOB_ID}"

export UV_PROJECT_ENVIRONMENT=${local_dir}/.venv
export UV_LINK_MODE=copy
export HF_HOME=$scratch_dir/.cache/huggingface
export TORCH_HOME=$scratch_dir/.cache/torch

cd /storage/home/hcoda1/8/amiyaguchi3/arc/animalclef-2026/users/anthony/experiments/001-unwrapping
mkdir -p artifacts logs

echo "Installing dependencies..."
uv sync

# Start GPU monitoring in background
nvidia-smi dmon -s pucvmet -d 2 > "logs/gpu-monitor-${SLURM_JOB_ID}.log" 2>&1 &
DMON_PID=$!
trap "kill $DMON_PID 2>/dev/null; wait $DMON_PID 2>/dev/null" EXIT

# Copy data to local node for fast I/O (only what's needed)
echo "Syncing data to local node (condition: $CONDITION)..."
data_dir="${local_dir}/data/SealID"
seg_dir="${local_dir}/data/SealIDSegmented"
laplacian_dir="${local_dir}/textures-laplacian"
lscm_dir="${local_dir}/textures-lscm"

# Always need SealID for metadata
mkdir -p "$data_dir"
rsync -a "$scratch_dir/data/SealID/" "$data_dir/"

case "$CONDITION" in
    baseline)
        mkdir -p "$seg_dir"
        rsync -a "$scratch_dir/data/SealIDSegmented/" "$seg_dir/"
        ;;
    laplacian)
        mkdir -p "$laplacian_dir"
        rsync -a "$scratch_dir/artifacts/001-unwrapping/textures-laplacian/" "$laplacian_dir/"
        ;;
    lscm)
        mkdir -p "$lscm_dir"
        rsync -a "$scratch_dir/artifacts/001-unwrapping/textures-lscm/" "$lscm_dir/"
        ;;
    all)
        mkdir -p "$seg_dir" "$laplacian_dir" "$lscm_dir"
        rsync -a "$scratch_dir/data/SealIDSegmented/" "$seg_dir/"
        rsync -a "$scratch_dir/artifacts/001-unwrapping/textures-laplacian/" "$laplacian_dir/"
        rsync -a "$scratch_dir/artifacts/001-unwrapping/textures-lscm/" "$lscm_dir/"
        ;;
esac
echo "Data sync complete."

echo "Running evaluation (condition: $CONDITION)..."
uv run python scripts/evaluate.py evaluate \
    --data-root "$data_dir" \
    --segmented-root "$seg_dir" \
    --texture-dir-laplacian "$laplacian_dir" \
    --texture-dir-lscm "$lscm_dir" \
    --condition "$CONDITION" \
    --limit "${LIMIT:-0}"

echo "End: $(date)"
