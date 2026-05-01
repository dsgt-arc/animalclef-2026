#!/bin/bash
#SBATCH --job-name=animalclef-species
#SBATCH --account=paceship-clef2026_animalclef
#SBATCH -N1 -n1 --cpus-per-task=6 --mem=64G
#SBATCH --gres=gpu:rtx_6000:1
#SBATCH -p gpu-rtx6000
#SBATCH -t480 -qinferno
#SBATCH --output=logs/animalclef-%x-%j.out

# Run one species of the AnimalCLEF 2026 pipeline under sbatch.
#
# Usage:
#   sbatch jobs/run-species.sbatch <species>
#
# Typical production orchestration is:
#   1) jobs/run-pair-model.sbatch
#   2) one jobs/run-species.sbatch per species in parallel
#   3) jobs/run-merge.sbatch

set -euo pipefail

SPECIES="${1:?Usage: sbatch jobs/run-species.sbatch <species>}"

PIPELINE_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$PIPELINE_DIR"
mkdir -p logs

echo "=============================================="
echo "Job: animalclef-species — $SPECIES"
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
PROFILE_DIR="${PROFILE_DIR:-$(mktemp -d "${LOCAL_JOB_ROOT}/timing.${SPECIES}.XXXXXX")}"
PROFILE_DIR=$(realpath -m "$PROFILE_DIR")
PROFILE_SUMMARY_PATH="${PROFILE_SUMMARY_PATH:-${JOB_SUMMARY_DIR}/${SPECIES}.summary.json}"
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
module load python/3.12.5
module load uv/0.9.17

export UV_PYTHON="${UV_PYTHON:-3.12}"

echo "Species:      $SPECIES"
echo "Data dir:     $DATA_DIR"
echo "Artifacts:    $ARTIFACTS_DIR"
echo "Config:       $CONFIG_PATH"
echo "Timing JSONL: $ANIMALCLEF_TIMING_PATH"
echo "Timing JSON:  $PROFILE_SUMMARY_PATH"
echo "Venv:         $UV_PROJECT_ENVIRONMENT"
echo ""

echo "Installing dependencies (CPU+GPU extras)..."
uv sync --python "$UV_PYTHON" --extra gpu
echo ""

echo "=== Running pipeline: $SPECIES ==="
START_TS=$(python - <<'PY'
import time
print(time.time())
PY
)
uv run animalclef species "$SPECIES" \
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

echo ""
echo "=== Summarizing species timing profile ==="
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
        "job_kind": "species",
        "species": r"${SPECIES}",
        "wall_s": float("${WALL_S}"),
        "config_path": r"${CONFIG_PATH}",
        "artifact_root": r"${ARTIFACTS_DIR}",
        "submission_path": r"${ARTIFACTS_DIR}/${SPECIES}/submission/species_submission.csv",
        "slurm_job_id": r"${SLURM_JOB_ID}",
    }
)
truth_path = r"${DATA_DIR}/dev_truth.csv"
submission_path = r"${ARTIFACTS_DIR}/${SPECIES}/submission/species_submission.csv"
if os.path.exists(truth_path) and os.path.exists(submission_path):
    import pandas as pd
    from animalclef.tasks.submission import compute_ari

    species_name = r"${SPECIES}"
    truth = pd.read_csv(truth_path)
    preds = pd.read_csv(submission_path)
    species_truth = truth.loc[truth["dataset"].astype(str) == species_name].copy()
    if len(species_truth):
        merged = species_truth.merge(preds, on="image_id", how="left")
        if merged["cluster"].isna().any():
            missing = int(merged["cluster"].isna().sum())
            summary["dev_ari_error"] = f"missing {missing} prediction rows"
        else:
            ari = compute_ari(merged["true_identity"], merged["cluster"])
            summary[f"ari_{species_name}"] = float(ari)
            summary["truth_rows"] = int(len(merged))
with open(r"${PROFILE_SUMMARY_PATH}", "w") as f:
    json.dump(summary, f, indent=2, sort_keys=True)
print(json.dumps(summary, indent=2, sort_keys=True))
print(f"METRIC wall_s={summary['wall_s']:.6f}")
for key in (f"ari_{summary['species']}", "truth_rows"):
    if key in summary:
        value = summary[key]
        if isinstance(value, float):
            print(f"METRIC {key}={value:.6f}")
        else:
            print(f"METRIC {key}={value}")
PY

echo ""
echo "=== Complete: $SPECIES ==="
date

echo ""
echo "Outputs:"
ls -lhR "$ARTIFACTS_DIR/$SPECIES/" 2>/dev/null || echo "  (no artifacts found)"
