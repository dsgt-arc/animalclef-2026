#!/bin/bash
#SBATCH --job-name=gf-roundtrip
#SBATCH --account=paceship-clef2026_animalclef
#SBATCH -N1 -n1 --cpus-per-task=6 --mem-per-cpu=5G
#SBATCH --gres=gpu:rtx_6000:1
#SBATCH -p gpu-rtx6000
#SBATCH -t60 -qembers
#SBATCH --output=logs/roundtrip-%j.out

# Round-trip diagnostic: project image onto mesh, render from same pose.
# Usage:
#   sbatch jobs/roundtrip.sbatch                    # default img_20668
#   sbatch jobs/roundtrip.sbatch img_20712          # specific image

set -eu

IMAGE_ID=${1:-img_20668}

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"

echo "=============================================="
echo "Diagnostic: Round-trip reconstruction"
echo "Image: ${IMAGE_ID}"
echo "=============================================="
date
echo ""

scratch_dir=$(realpath ~/scratch/animalclef-2026)
repo_root=$(git rev-parse --show-toplevel)
fauna_checkpoint="${repo_root}/vendor/3DAnimals/results/fauna/pretrained_fauna/pretrained_fauna.pth"
prepared_dir="${repo_root}/users/anthony/experiments/002-lynx-texture-stitching/artifacts/prepared"
export CZECHLYNX_ROOT="${scratch_dir}/data/czechlynx"

export UV_PROJECT_ENVIRONMENT="${TMPDIR}/.venv"
export UV_LINK_MODE=copy

echo "Installing dependencies..."
uv sync
uv pip install --python "${UV_PROJECT_ENVIRONMENT}/bin/python" --no-build-isolation git+https://github.com/NVlabs/nvdiffrast
uv pip install --python "${UV_PROJECT_ENVIRONMENT}/bin/python" --no-build-isolation git+https://github.com/facebookresearch/pytorch3d.git
echo ""

uv run python scripts/roundtrip_diagnostic.py \
    --image-id "${IMAGE_ID}" \
    --identity lynx_006 \
    --canonical artifacts/raw/canonical.npz \
    --checkpoint "${fauna_checkpoint}" \
    --prepared-dir "${prepared_dir}" \
    --highres-root "${CZECHLYNX_ROOT}" \
    --metadata-csv "${CZECHLYNX_ROOT}/metadata.csv" \
    --output artifacts/output/roundtrip/

echo ""
echo "=== Done ==="
date
echo ""
echo "Outputs:"
ls -lh artifacts/output/roundtrip/${IMAGE_ID}_* 2>/dev/null || echo "  (no output)"
