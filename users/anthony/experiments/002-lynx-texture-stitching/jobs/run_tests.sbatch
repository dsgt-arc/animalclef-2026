#!/bin/bash
#SBATCH --job-name=lynx-tests
#SBATCH --account=paceship-clef2026_animalclef
#SBATCH -N1 -n1 --cpus-per-task=4 --mem-per-cpu=4G
#SBATCH --gres=gpu:rtx_6000:1
#SBATCH -q embers
#SBATCH -t120
#SBATCH --output=logs/tests-%j.out

# Usage: sbatch jobs/run_tests.sbatch
#        sbatch jobs/run_tests.sbatch --fauna   # Include Fauna inference tests
#
# Runs all tests for the lynx-stitching experiment
# Fauna tests require: nvdiffrast installed + checkpoint downloaded
# Run setup_fauna.sbatch first if Fauna tests are needed

set -eu

cd ${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}
REPO_ROOT=$(git rev-parse --show-toplevel)

# Check for --fauna flag
RUN_FAUNA_TESTS=false
if [[ "${1:-}" == "--fauna" ]]; then
    RUN_FAUNA_TESTS=true
fi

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
echo "Run Fauna tests: $RUN_FAUNA_TESTS"
echo ""

# Load CUDA 12.6 to match PyTorch's CUDA version (12.8)
# System default is 13.0 which causes mismatch
module load cuda/12.6.1
echo "CUDA: $(nvcc --version | grep release)"

# Install dependencies
echo "Installing dependencies..."
uv sync

# Install nvdiffrast if running Fauna tests
if [ "$RUN_FAUNA_TESTS" = true ]; then
    echo ""
    echo "Installing nvdiffrast for Fauna tests..."
    # Install CUDA extensions (nvdiffrast and pytorch3d)
    uv pip install --python "${UV_PROJECT_ENVIRONMENT}/bin/python" --no-build-isolation git+https://github.com/NVlabs/nvdiffrast
    uv pip install --python "${UV_PROJECT_ENVIRONMENT}/bin/python" --no-build-isolation git+https://github.com/facebookresearch/pytorch3d.git

    # Verify nvdiffrast
    uv run python -c "import nvdiffrast.torch as dr; dr.RasterizeCudaContext(); print('nvdiffrast OK')"

    # Check checkpoint
    CHECKPOINT="${REPO_ROOT}/vendor/3DAnimals/results/fauna/pretrained_fauna/pretrained_fauna.pth"
    if [ ! -f "$CHECKPOINT" ]; then
        echo ""
        echo "WARNING: Fauna checkpoint not found at $CHECKPOINT"
        echo "Run setup_fauna.sbatch first to download the checkpoint."
        echo "Fauna inference tests will be skipped."
    else
        echo "Fauna checkpoint found: $CHECKPOINT"
    fi
fi

# Run tests
echo ""
echo "=== Running Tests ==="

if [ "$RUN_FAUNA_TESTS" = true ]; then
    # Run all tests including Fauna inference
    echo "Running ALL tests (including Fauna inference)..."
    uv run pytest tests/ -v --tb=short -s
else
    # Skip slow Fauna inference tests
    echo "Running tests (excluding slow Fauna inference)..."
    uv run pytest tests/ -v --tb=short --ignore=tests/test_fauna_import.py
    echo ""
    echo "Note: Fauna import tests skipped. Use --fauna flag to include them."
fi

echo ""
echo "=== Tests Complete ==="
date
