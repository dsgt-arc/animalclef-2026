#!/bin/bash
#SBATCH --job-name=lynx-tests
#SBATCH --account=paceship-dsgt_clef2026
#SBATCH -N1 -n1 --cpus-per-task=4 --mem-per-cpu=4G
#SBATCH --gres=gpu:1
#SBATCH -p gpu-rtx6000
#SBATCH -t30 -qembers
#SBATCH --output=logs/tests-%j.out

# Usage: sbatch jobs/run_tests.sbatch
#
# Runs all tests for the lynx-stitching experiment
# Includes GPU-dependent tests (nvdiffrast, Fauna)

set -eu

cd ${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}

echo "=============================================="
echo "Job: Lynx Texture Stitching Tests"
echo "=============================================="
hostname
date
nvidia-smi
echo ""

# Install venv to TMPDIR (NVMe) for fast I/O during job
export UV_PROJECT_ENVIRONMENT="${TMPDIR}/.venv"
export UV_LINK_MODE=copy

echo "Venv: $UV_PROJECT_ENVIRONMENT"
echo ""

# Install dependencies
echo "Installing dependencies..."
uv sync

# Run all tests
echo ""
echo "Running all tests..."
uv run pytest tests/ -v --tb=short

echo ""
echo "=== Tests Complete ==="
date
