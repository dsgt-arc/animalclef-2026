#!/bin/bash
#SBATCH --job-name=animalclef-lynx-canonical
#SBATCH --account=paceship-clef2026_animalclef
#SBATCH -N1 -n1 --cpus-per-task=8 --mem-per-cpu=8G
#SBATCH --gres=gpu:1
#SBATCH -p gpu-rtx6000
#SBATCH -t720 -qinferno
#SBATCH --output=logs/animalclef-%x-%j.out

# Run LynxID2025 with the canonical-UV preprocessing op enabled. Every
# active local-matching branch (lg_superpoint, lg_sift, lg_aliked, lg_disk)
# reads the per-image canonical UV PNG instead of the original camera-trap
# frame; global features (MiewID) keep using the natural image. Wraps
# run-species.sbatch's mechanics with a different CONFIG_PATH that turns
# Fauna3D on for lynx only.

set -euo pipefail

# Slurm copies the submitted script to a spool path before execution, so $0 /
# BASH_SOURCE cannot reliably identify the checkout. Resolve from an explicit
# PIPELINE_DIR first, then from the submission directory (supporting both
# `cd pipeline && sbatch jobs/...` and `sbatch pipeline/jobs/...`).
if [ -z "${PIPELINE_DIR:-}" ]; then
    if [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "${SLURM_SUBMIT_DIR}/pyproject.toml" ] && [ -d "${SLURM_SUBMIT_DIR}/src/animalclef" ]; then
        PIPELINE_DIR="${SLURM_SUBMIT_DIR}"
    elif [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "${SLURM_SUBMIT_DIR}/pipeline/pyproject.toml" ]; then
        PIPELINE_DIR="${SLURM_SUBMIT_DIR}/pipeline"
    else
        echo "ERROR: Could not infer pipeline checkout. Submit from repo root/pipeline or set PIPELINE_DIR." >&2
        exit 1
    fi
fi
PIPELINE_DIR="$(realpath "$PIPELINE_DIR")"
cd "$PIPELINE_DIR"
mkdir -p logs

echo "=============================================="
echo "Job: animalclef-lynx-canonical"
echo "=============================================="
hostname
date
nvidia-smi
echo ""

DATA_DIR="${DATA_DIR:-$(realpath ~/scratch/animalclef-2026/data/animal-clef-2026)}"
ARTIFACTS_DIR="${ARTIFACTS_DIR:-$(realpath ~/scratch/animalclef-2026/artifacts/pipeline-lynx-canonical)}"
CONFIG_PATH="${CONFIG_PATH:-$(realpath species_config.lynx-canonical.yaml)}"
LIMIT="${LIMIT:-${1:-0}}"
REPO_ROOT="${REPO_ROOT:-$(cd "$PIPELINE_DIR/.." && pwd)}"
FAUNA_ROOT="${FAUNA_ROOT:-${REPO_ROOT}/vendor/3DAnimals}"
JOB_SUMMARY_DIR="${JOB_SUMMARY_DIR:-${ARTIFACTS_DIR}/job_summaries}"
mkdir -p "$ARTIFACTS_DIR" "$JOB_SUMMARY_DIR"

LOCAL_JOB_ROOT="${TMPDIR}/${SLURM_JOB_ID}"
mkdir -p "$LOCAL_JOB_ROOT"
PROFILE_DIR="${PROFILE_DIR:-$(mktemp -d "${LOCAL_JOB_ROOT}/timing.lynx-canonical.XXXXXX")}"
PROFILE_DIR=$(realpath -m "$PROFILE_DIR")
PROFILE_SUMMARY_PATH="${PROFILE_SUMMARY_PATH:-${JOB_SUMMARY_DIR}/LynxID2025.canonical.summary.json}"
mkdir -p "$PROFILE_DIR" "$(dirname "$PROFILE_SUMMARY_PATH")"

cleanup() {
    rm -rf "$LOCAL_JOB_ROOT"
}
trap cleanup EXIT INT TERM

export ANIMALCLEF_TIMING_PATH="${ANIMALCLEF_TIMING_PATH:-${PROFILE_DIR}/timing.jsonl}"
export HF_HOME=$(realpath ~/scratch/animalclef-2026/.cache/huggingface)
export TORCH_HOME=$(realpath ~/scratch/animalclef-2026/.cache/torch)
mkdir -p "$HF_HOME" "$TORCH_HOME"

export UV_CACHE_DIR="${UV_CACHE_DIR:-$(realpath ~/scratch/.cache/uv)}"
export UV_PROJECT_ENVIRONMENT="${TMPDIR}/${SLURM_JOB_ID}/.venv"
export UV_LINK_MODE=copy
export FAUNA_ROOT

module load cuda/12.6.1

echo "Data dir:    $DATA_DIR"
echo "Artifacts:   $ARTIFACTS_DIR"
echo "Config:      $CONFIG_PATH"
echo "Limit:       $LIMIT (0 = full dataset)"
echo "Fauna root:  $FAUNA_ROOT"
echo "Venv:        $UV_PROJECT_ENVIRONMENT"
echo ""

if [ ! -f "${FAUNA_ROOT}/results/fauna/pretrained_fauna/pretrained_fauna.pth" ]; then
    echo "ERROR: Fauna checkpoint missing under ${FAUNA_ROOT}." >&2
    echo "       Run users/anthony/experiments/002-lynx-texture-stitching/jobs/setup_fauna.sbatch first." >&2
    exit 1
fi

if ! compgen -G "${FAUNA_ROOT}/data/tets/*_tets.npz" >/dev/null; then
    echo "ERROR: Fauna tetrahedral grids missing under ${FAUNA_ROOT}/data/tets." >&2
    echo "       Run users/anthony/experiments/002-lynx-texture-stitching/jobs/setup_fauna.sbatch first." >&2
    exit 1
fi

echo "Installing dependencies (gpu first, then fauna)..."
# nvdiffrast (in [fauna]) is `no-build-isolation` and imports torch at
# install time, so `gpu` must complete before `fauna` runs.
uv sync --extra gpu
uv sync --extra gpu --extra fauna
uv run python - <<'PY'
import cv2
import matplotlib
import nvdiffrast.torch as dr
import pytorch3d
import sys
import os
fauna_root = os.environ["FAUNA_ROOT"]
sys.path.insert(0, fauna_root)
from model import build_model  # noqa: F401
print("Fauna import surface OK")
PY
echo ""

echo "=== Running pipeline: LynxID2025 (canonical UV) ==="
START_TS=$(python - <<'PY'
import time
print(time.time())
PY
)
uv run animalclef species LynxID2025 \
    --data-root "$DATA_DIR" \
    --artifact-root "$ARTIFACTS_DIR" \
    --config "$CONFIG_PATH" \
    --workers "${SLURM_CPUS_PER_TASK:-8}" \
    --limit "$LIMIT"
END_TS=$(python - <<'PY'
import time
print(time.time())
PY
)
WALL_S=$(python - <<PY
start=float("$START_TS")
end=float("$END_TS")
print(f"{end-start:.6f}")
PY
)

echo ""
echo "=== Summarizing timing profile ==="
uv run python - <<PY
import json
import os
from animalclef.timing import summarize_timing

path = r"${ANIMALCLEF_TIMING_PATH}"
summary = (
    summarize_timing(path)
    if os.path.exists(path)
    else {"total_timed_s": 0.0, "events": [], "species_events": []}
)
summary.update(
    {
        "job_kind": "species-canonical",
        "species": "LynxID2025",
        "wall_s": float("${WALL_S}"),
        "config_path": r"${CONFIG_PATH}",
        "artifact_root": r"${ARTIFACTS_DIR}",
        "limit": int("${LIMIT}"),
        "slurm_job_id": r"${SLURM_JOB_ID}",
    }
)
with open(r"${PROFILE_SUMMARY_PATH}", "w") as f:
    json.dump(summary, f, indent=2, sort_keys=True)
print(json.dumps(summary, indent=2, sort_keys=True))
print(f"METRIC wall_s={summary['wall_s']:.6f}")
PY

echo ""
echo "=== Complete ==="
date
