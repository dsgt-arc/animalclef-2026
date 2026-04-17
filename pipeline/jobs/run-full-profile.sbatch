#!/bin/bash
#SBATCH --job-name=animalclef-full-profile
#SBATCH --account=paceship-clef2026_animalclef
#SBATCH -N1 -n1 --cpus-per-task=8 --mem-per-cpu=8G
#SBATCH --gres=gpu:1
#SBATCH -p gpu-rtx6000
#SBATCH -t720 -qinferno
#SBATCH --output=logs/animalclef-%x-%j.out

set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
PIPELINE_DIR="${REPO_ROOT}/pipeline"
cd "$PIPELINE_DIR"
mkdir -p logs

echo "=============================================="
echo "Job: animalclef-full-profile (100%)"
echo "=============================================="
hostname
date
nvidia-smi
echo ""

DATA_DIR=$(realpath ~/scratch/animalclef-2026/data/animal-clef-2026)
CONFIG_PATH="${CONFIG_PATH:-$(realpath species_config.yaml)}"
ARTIFACTS_DIR="${ARTIFACTS_DIR:-$(realpath -m ~/scratch/animalclef-2026/artifacts/full-profile/${SLURM_JOB_ID})}"
PROFILE_SUMMARY_PATH="${PROFILE_SUMMARY_PATH:-$(realpath -m ~/scratch/animalclef-2026/artifacts/full-profile/${SLURM_JOB_ID}/summary.json)}"
mkdir -p "$ARTIFACTS_DIR" "$(dirname "$PROFILE_SUMMARY_PATH")"

export ANIMALCLEF_TIMING_PATH="${ANIMALCLEF_TIMING_PATH:-${ARTIFACTS_DIR}/timing.jsonl}"
export HF_HOME=$(realpath ~/scratch/animalclef-2026/.cache/huggingface)
export TORCH_HOME=$(realpath ~/scratch/animalclef-2026/.cache/torch)
mkdir -p "$HF_HOME" "$TORCH_HOME"

export UV_CACHE_DIR="${UV_CACHE_DIR:-$(realpath ~/scratch/.cache/uv)}"
LOCAL_VENV="${TMPDIR}/${SLURM_JOB_ID}/.venv"
export UV_PROJECT_ENVIRONMENT="$LOCAL_VENV"
export UV_LINK_MODE=copy
mkdir -p "$(dirname "$LOCAL_VENV")"

module load cuda/12.6.1

echo "Data dir:     $DATA_DIR"
echo "Config:       $CONFIG_PATH"
echo "Artifacts:    $ARTIFACTS_DIR"
echo "Timing JSONL: $ANIMALCLEF_TIMING_PATH"
echo "Timing JSON:  $PROFILE_SUMMARY_PATH"
echo ""

echo "Installing venv onto local NVMe from cached wheels..."
time uv sync --extra gpu
echo ""

echo "=== Running full 100% pipeline via Luigi merge ==="
START_TS=$(python - <<'PY'
import time
print(time.time())
PY
)
uv run animalclef merge \
    --data-root "$DATA_DIR" \
    --artifact-root "$ARTIFACTS_DIR" \
    --config "$CONFIG_PATH" \
    --workers 1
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

echo "=== Summarizing full timing profile ==="
uv run python - <<PY
import json
from animalclef.timing import summarize_timing
summary = summarize_timing(r"${ANIMALCLEF_TIMING_PATH}")
summary["full_wall_s"] = float("${WALL_S}")
with open(r"${PROFILE_SUMMARY_PATH}", "w") as f:
    json.dump(summary, f, indent=2, sort_keys=True)
print(json.dumps(summary, indent=2, sort_keys=True))
print(f"METRIC full_wall_s={summary['full_wall_s']:.6f}")
PY

echo ""
echo "=== Complete: animalclef-full-profile ==="
date
