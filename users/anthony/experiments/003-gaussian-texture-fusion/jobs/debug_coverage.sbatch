#!/bin/bash
#SBATCH --job-name=gf-debug
#SBATCH --account=paceship-clef2026_animalclef
#SBATCH -N1 -n1 --cpus-per-task=8 --mem-per-cpu=4G
#SBATCH --gres=gpu:1
#SBATCH -p gpu-rtx6000
#SBATCH -t30 -qembers
#SBATCH --output=logs/debug-%j.out

set -eu
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"

export UV_PROJECT_ENVIRONMENT="${TMPDIR}/.venv"
export UV_LINK_MODE=copy

uv sync
uv pip install --python "${UV_PROJECT_ENVIRONMENT}/bin/python" --no-build-isolation git+https://github.com/NVlabs/nvdiffrast
uv pip install --python "${UV_PROJECT_ENVIRONMENT}/bin/python" --no-build-isolation git+https://github.com/facebookresearch/pytorch3d.git

echo ""
echo "=== Coverage Diagnostic ==="
uv run python scripts/debug_coverage.py
