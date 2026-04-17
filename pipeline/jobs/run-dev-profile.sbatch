#!/bin/bash
#SBATCH --job-name=animalclef-dev-profile
#SBATCH --account=paceship-clef2026_animalclef
#SBATCH -N1 -n1 --cpus-per-task=8 --mem-per-cpu=8G
#SBATCH --gres=gpu:1
#SBATCH -p gpu-rtx6000
#SBATCH -t60 -qinferno
#SBATCH --output=logs/animalclef-%x-%j.out

set -euo pipefail

DEV_FRACTION="${1:-0.10}"
DEV_SEED="${2:-42}"
KNOWN_FRAC="${KNOWN_FRAC:-0.60}"
TEXAS_FRACTION="${TEXAS_FRACTION:-${DEV_FRACTION}}"
SPECIES_FRACTIONS_JSON="${SPECIES_FRACTIONS_JSON:-}"

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
PIPELINE_DIR="${REPO_ROOT}/pipeline"
cd "$PIPELINE_DIR"
mkdir -p logs

echo "=============================================="
echo "Job: animalclef-dev-profile (fraction=${DEV_FRACTION}, seed=${DEV_SEED})"
echo "=============================================="
hostname
date
nvidia-smi
echo ""

FULL_DATA_DIR=$(realpath ~/scratch/animalclef-2026/data/animal-clef-2026)
DEV_DATA_DIR="${DEV_DATA_DIR:-$(realpath -m ~/scratch/animalclef-2026/data/devsets/principled-f${DEV_FRACTION//./p}-s${DEV_SEED})}"
CONFIG_PATH="${CONFIG_PATH:-$(realpath species_config.dev.yaml)}"
LOCAL_JOB_ROOT="${TMPDIR}/${SLURM_JOB_ID}"
mkdir -p "$LOCAL_JOB_ROOT"

if [ -n "${ARTIFACTS_DIR:-}" ]; then
    ARTIFACTS_DIR=$(realpath -m "$ARTIFACTS_DIR")
else
    ARTIFACTS_DIR="$(mktemp -d "${LOCAL_JOB_ROOT}/animalclef-dev-profile.XXXXXX")"
fi

PROFILE_DIR="${PROFILE_DIR:-$(mktemp -d "${LOCAL_JOB_ROOT}/timing.XXXXXX")}"
PROFILE_DIR=$(realpath -m "$PROFILE_DIR")
PROFILE_SUMMARY_PATH="${PROFILE_SUMMARY_PATH:-${PROFILE_DIR}/summary.json}"
export ANIMALCLEF_TIMING_PATH="${PROFILE_DIR}/timing.jsonl"
mkdir -p "$PROFILE_DIR" "$(dirname "$PROFILE_SUMMARY_PATH")"

cleanup() {
    rm -rf "$LOCAL_JOB_ROOT"
}
trap cleanup EXIT INT TERM

export HF_HOME=$(realpath ~/scratch/animalclef-2026/.cache/huggingface)
export TORCH_HOME=$(realpath ~/scratch/animalclef-2026/.cache/torch)
mkdir -p "$HF_HOME" "$TORCH_HOME"

export UV_CACHE_DIR="${UV_CACHE_DIR:-$(realpath ~/scratch/.cache/uv)}"
LOCAL_VENV="${TMPDIR}/${SLURM_JOB_ID}/.venv"
export UV_PROJECT_ENVIRONMENT="$LOCAL_VENV"
export UV_LINK_MODE=copy
mkdir -p "$(dirname "$LOCAL_VENV")"

module load cuda/12.6.1

echo "Full data:    $FULL_DATA_DIR"
echo "Dev data:     $DEV_DATA_DIR"
echo "Config:       $CONFIG_PATH"
echo "Artifacts:    $ARTIFACTS_DIR"
echo "Timing JSONL: $ANIMALCLEF_TIMING_PATH"
echo "Timing JSON:  $PROFILE_SUMMARY_PATH"
echo ""

echo "Installing venv onto local NVMe from cached wheels..."
time uv sync --extra gpu
echo ""

echo "=== Creating / refreshing principled dev root ==="
MAKE_DEV_ARGS=(
    --source-root "$FULL_DATA_DIR"
    --output-root "$DEV_DATA_DIR"
    --fraction "$DEV_FRACTION"
    --seed "$DEV_SEED"
    --known-frac "$KNOWN_FRAC"
    --texas-fraction "$TEXAS_FRACTION"
)
if [ -n "$SPECIES_FRACTIONS_JSON" ]; then
    MAKE_DEV_ARGS+=(--species-fractions-json "$SPECIES_FRACTIONS_JSON")
fi
uv run animalclef make-dev-root "${MAKE_DEV_ARGS[@]}"
echo ""

echo "=== Running dev pipeline via Luigi merge ==="
START_TS=$(python - <<'PY'
import time
print(time.time())
PY
)
uv run animalclef merge \
    --data-root "$DEV_DATA_DIR" \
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
echo ""

echo "=== Computing dev ARI and timing summary ==="
uv run python - <<PY
import json
from animalclef.devset import compute_dev_ari
from animalclef.timing import summarize_timing

submission = r"${ARTIFACTS_DIR}/submission.csv"
truth = r"${DEV_DATA_DIR}/dev_truth.csv"
summary = summarize_timing(r"${ANIMALCLEF_TIMING_PATH}")
summary.update(compute_dev_ari(submission, truth))
summary["wall_s"] = float("${WALL_S}")
with open(r"${PROFILE_SUMMARY_PATH}", "w") as f:
    json.dump(summary, f, indent=2, sort_keys=True)
print(json.dumps(summary, indent=2, sort_keys=True))
print(f"METRIC wall_s={summary['wall_s']:.6f}")
print(f"METRIC ari_mean={summary['ari_mean']:.6f}")
print(f"METRIC truth_rows={summary['truth_rows']:.0f}")
manifest_path = r"${DEV_DATA_DIR}/dev_manifest.json"
with open(manifest_path) as f:
    manifest = json.load(f)
print(f"METRIC dev_test_images={float(manifest['totals']['dev_test_images']):.0f}")
for key in ('ari_LynxID2025', 'ari_SalamanderID2025', 'ari_SeaTurtleID2022'):
    if key in summary:
        print(f"METRIC {key}={summary[key]:.6f}")
PY

echo ""
echo "=== Complete: animalclef-dev-profile ==="
date
