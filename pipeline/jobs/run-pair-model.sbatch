#!/bin/bash
#SBATCH --job-name=animalclef-pair-model
#SBATCH --account=paceship-clef2026_animalclef
#SBATCH -N1 -n1 --cpus-per-task=8 --mem-per-cpu=8G
#SBATCH --gres=gpu:1
#SBATCH -p gpu-rtx6000
#SBATCH -t240 -qinferno
#SBATCH --output=logs/animalclef-%x-%j.out

# Fit the shared cross-species pair model once before per-species fan-out.
#
# Usage:
#   sbatch jobs/run-pair-model.sbatch

set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
PIPELINE_DIR="${REPO_ROOT}/pipeline"
cd "$PIPELINE_DIR"
mkdir -p logs

echo "=============================================="
echo "Job: animalclef-pair-model"
echo "=============================================="
hostname
date
nvidia-smi
echo ""

DATA_DIR="${DATA_DIR:-$(realpath ~/scratch/animalclef-2026/data/animal-clef-2026)}"
ARTIFACTS_DIR="${ARTIFACTS_DIR:-$(realpath ~/scratch/animalclef-2026/artifacts/pipeline)}"
CONFIG_PATH="${CONFIG_PATH:-$(realpath species_config.yaml)}"
JOB_SUMMARY_DIR="${JOB_SUMMARY_DIR:-${ARTIFACTS_DIR}/job_summaries}"
mkdir -p "$ARTIFACTS_DIR" "$JOB_SUMMARY_DIR"

LOCAL_JOB_ROOT="${TMPDIR}/${SLURM_JOB_ID}"
mkdir -p "$LOCAL_JOB_ROOT"
PROFILE_DIR="${PROFILE_DIR:-$(mktemp -d "${LOCAL_JOB_ROOT}/timing.pair-model.XXXXXX")}"
PROFILE_DIR=$(realpath -m "$PROFILE_DIR")
PROFILE_SUMMARY_PATH="${PROFILE_SUMMARY_PATH:-${JOB_SUMMARY_DIR}/pair-model.summary.json}"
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

module load cuda/12.6.1

echo "Data dir:     $DATA_DIR"
echo "Artifacts:    $ARTIFACTS_DIR"
echo "Config:       $CONFIG_PATH"
echo "Timing JSONL: $ANIMALCLEF_TIMING_PATH"
echo "Timing JSON:  $PROFILE_SUMMARY_PATH"
echo "Venv:         $UV_PROJECT_ENVIRONMENT"
echo ""

echo "Installing dependencies (CPU+GPU extras)..."
uv sync --extra gpu
echo ""

echo "=== Fitting shared pair model ==="
START_TS=$(python - <<'PY'
import time
print(time.time())
PY
)
uv run animalclef pair-model \
    --data-root "$DATA_DIR" \
    --artifact-root "$ARTIFACTS_DIR" \
    --config "$CONFIG_PATH" \
    --workers "${SLURM_CPUS_PER_TASK:-8}"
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

echo "=== Summarizing pair-model timing profile ==="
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
        "job_kind": "pair_model",
        "wall_s": float("${WALL_S}"),
        "config_path": r"${CONFIG_PATH}",
        "artifact_root": r"${ARTIFACTS_DIR}",
        "model_path": r"${ARTIFACTS_DIR}/pair_model/pair_model.pkl",
        "iso_map_path": r"${ARTIFACTS_DIR}/pair_model/iso_map.pkl",
        "slurm_job_id": r"${SLURM_JOB_ID}",
    }
)
with open(r"${PROFILE_SUMMARY_PATH}", "w") as f:
    json.dump(summary, f, indent=2, sort_keys=True)
print(json.dumps(summary, indent=2, sort_keys=True))
print(f"METRIC wall_s={summary['wall_s']:.6f}")
PY

echo ""
echo "=== Complete: animalclef-pair-model ==="
date

echo ""
echo "Outputs:"
ls -lh "$ARTIFACTS_DIR/pair_model/pair_model.pkl" "$ARTIFACTS_DIR/pair_model/iso_map.pkl"
