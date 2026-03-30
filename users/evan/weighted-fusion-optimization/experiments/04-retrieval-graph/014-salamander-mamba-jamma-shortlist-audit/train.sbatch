#!/bin/bash
#SBATCH --job-name=014-sal-matchers
#SBATCH --output=/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/artifacts/slurm-%A_%a.out
#SBATCH --error=/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/artifacts/slurm-%A_%a.err
#SBATCH --array=0-2%2
#SBATCH --nodes=1
#SBATCH --partition=b.q
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=24:00:00

set -euxo pipefail

echo "Job ID: ${SLURM_JOB_ID}"
echo "Array task: ${SLURM_ARRAY_TASK_ID}"
echo "Node: ${SLURM_NODELIST}"
echo "Start time: $(date)"
echo "Working directory: $(pwd)"

cd /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization

MATCHER_CUDA_MODULE="${MATCHER_CUDA_MODULE:-nvhpc-hpcx-cuda12/25.7}"
MATCHER_CUDA_HOME="${MATCHER_CUDA_HOME:-/opt/nvidia/hpc_sdk/Linux_x86_64/25.7/cuda/12.9}"
WORKSPACE_PATH="${PATH}"
WORKSPACE_LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
WORKSPACE_CUDA_HOME="${CUDA_HOME:-}"

AC_SCRATCH_ROOT="${SCRATCH:-$HOME/scratch}"
AC_RUNTIME_ROOT="${AC_SCRATCH_ROOT}/animalclef-2026/runtime"
AC_RUNTIME_DIR="${AC_RUNTIME_ROOT}/${SLURM_JOB_ID:-local}${SLURM_ARRAY_TASK_ID:+-${SLURM_ARRAY_TASK_ID}}"
AC_CACHE_ROOT="${AC_SCRATCH_ROOT}/animalclef-2026"
mkdir -p "${AC_RUNTIME_DIR}"

export TMPDIR="${AC_RUNTIME_DIR}"
export TMP="${AC_RUNTIME_DIR}"
export TEMP="${AC_RUNTIME_DIR}"
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/.venv}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${AC_CACHE_ROOT}/.uv-cache}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$HOME/scratch/.cache}"
export UV_LINK_MODE="${UV_LINK_MODE:-clone}"
export HF_HOME="${HF_HOME:-${XDG_CACHE_HOME}/huggingface}"
export TORCH_HOME="${TORCH_HOME:-${AC_RUNTIME_DIR}/torch}"
unset VIRTUAL_ENV
mkdir -p "${AC_RUNTIME_ROOT}" "${XDG_CACHE_HOME}" "${HF_HOME}" "${TORCH_HOME}" "${UV_CACHE_DIR}"

TOOLS_DIR="${PWD}/tools"
CHECKPOINT_DIR="${TOOLS_DIR}/checkpoints"

export MAMBAGLUE_REPO_DIR="${MAMBAGLUE_REPO_DIR:-${TOOLS_DIR}/MambaGlue}"
export MAMBAGLUE_WEIGHTS_PATH="${MAMBAGLUE_WEIGHTS_PATH:-${CHECKPOINT_DIR}/superpoint_mambaglue.tar}"
export JAMMA_REPO_DIR="${JAMMA_REPO_DIR:-${TOOLS_DIR}/JamMa}"
export JAMMA_CKPT_PATH="${JAMMA_CKPT_PATH:-${CHECKPOINT_DIR}/jamma.ckpt}"
export JAMMA_MAIN_CFG_PATH="${JAMMA_MAIN_CFG_PATH:-${JAMMA_REPO_DIR}/configs/jamma/outdoor/test.py}"
export JAMMA_DATA_CFG_PATH="${JAMMA_DATA_CFG_PATH:-${JAMMA_REPO_DIR}/configs/data/megadepth_test_1500.py}"
export MATCHER_PYTHON="${MATCHER_PYTHON:-}"
export MAMBAGLUE_PYTHON="${MAMBAGLUE_PYTHON:-}"
export JAMMA_PYTHON="${JAMMA_PYTHON:-${MATCHER_PYTHON:-}}"
export MAMBAGLUE_RUNTIME_MODE="${MAMBAGLUE_RUNTIME_MODE:-workspace}"
export JAMMA_RUNTIME_MODE="${JAMMA_RUNTIME_MODE:-matcher}"
mkdir -p "${TORCH_HOME}/hub/checkpoints"
if [[ -f "${CHECKPOINT_DIR}/convnextv2_nano_pretrain.ckpt" ]]; then
  cp -f "${CHECKPOINT_DIR}/convnextv2_nano_pretrain.ckpt" "${TORCH_HOME}/hub/checkpoints/convnextv2_nano_pretrain.ckpt" || true
fi

CONFIGS=(
  "experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/configs/salamander-mega-squarepad-vflip-global.yaml"
  "experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/configs/salamander-mega-squarepad-vflip-mambaglue.yaml"
  "experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/configs/salamander-mega-squarepad-vflip-jamma.yaml"
)

CONFIG_PATH="${CONFIGS[$SLURM_ARRAY_TASK_ID]}"
CONFIG_STEM="$(basename "${CONFIG_PATH}" .yaml)"
RUN_DIR_SUFFIX="${RUN_DIR_SUFFIX:-}"
CONTROL_RUN_DIR_SUFFIX="${CONTROL_RUN_DIR_SUFFIX:-${RUN_DIR_SUFFIX}}"
RUN_DIR="experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/artifacts/${CONFIG_STEM}${RUN_DIR_SUFFIX}"
CONTROL_RUN_DIR="experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/artifacts/salamander-mega-squarepad-vflip-global${CONTROL_RUN_DIR_SUFFIX}"
mkdir -p "${RUN_DIR}"

CACHE_LIMIT_SUFFIX=""
if [[ -n "${AUDIT_LIMIT_ITEMS:-}" ]]; then
  CACHE_LIMIT_SUFFIX="-limit${AUDIT_LIMIT_ITEMS}"
fi
PREPROCESSED_CACHE_DIR="${PREPROCESSED_CACHE_DIR:-experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/artifacts/preprocessed-salamander-squarepad${CACHE_LIMIT_SUFFIX}}"
PREPROCESS_SEG_DEVICE="${PREPROCESS_SEG_DEVICE:-cpu}"

export AC_CODEX_AUTO_REVIEW="${AC_CODEX_AUTO_REVIEW:-0}"

source scripts/slurm/common_job_status.sh
ac_status_init "${RUN_DIR}" "014-sal-matchers" "${CONFIG_PATH}"
ac_status_start_heartbeat
trap 'ac_status_finish $?' EXIT

EXTRA_ARGS=()
if [[ -n "${AUDIT_LIMIT_ITEMS:-}" ]]; then
  EXTRA_ARGS+=(--limit-items "${AUDIT_LIMIT_ITEMS}")
fi

run_workspace_python() {
  activate_workspace_cuda_runtime
  uv run python -u "$@"
}

activate_workspace_cuda_runtime() {
  export PATH="${WORKSPACE_PATH}"
  export LD_LIBRARY_PATH="${WORKSPACE_LD_LIBRARY_PATH}"
  if [[ -n "${WORKSPACE_CUDA_HOME}" ]]; then
    export CUDA_HOME="${WORKSPACE_CUDA_HOME}"
  else
    unset CUDA_HOME
  fi
}

activate_matcher_cuda_runtime() {
  module load "${MATCHER_CUDA_MODULE}"
  export CUDA_HOME="${MATCHER_CUDA_HOME}"
  export PATH="${CUDA_HOME}/bin:${WORKSPACE_PATH}"
  if [[ -n "${WORKSPACE_LD_LIBRARY_PATH}" ]]; then
    export LD_LIBRARY_PATH="${CUDA_HOME}/targets/x86_64-linux/lib:${WORKSPACE_LD_LIBRARY_PATH}"
  else
    export LD_LIBRARY_PATH="${CUDA_HOME}/targets/x86_64-linux/lib"
  fi
}

run_audit_python() {
  local audit_python=""
  local runtime_mode="workspace"
  case "${SLURM_ARRAY_TASK_ID}" in
    1)
      audit_python="${MAMBAGLUE_PYTHON}"
      runtime_mode="${MAMBAGLUE_RUNTIME_MODE}"
      ;;
    2)
      audit_python="${JAMMA_PYTHON}"
      runtime_mode="${JAMMA_RUNTIME_MODE}"
      ;;
  esac

  case "${runtime_mode}" in
    workspace)
      activate_workspace_cuda_runtime
      ;;
    matcher)
      activate_matcher_cuda_runtime
      ;;
    *)
      echo "Unsupported runtime mode for task ${SLURM_ARRAY_TASK_ID}: ${runtime_mode}" >&2
      return 1
      ;;
  esac

  if [[ -n "${audit_python}" ]]; then
    "${audit_python}" -u "$@"
  else
    uv run python -u "$@"
  fi
}

validate_mambaglue_runtime() {
  if [[ ! -d "${MAMBAGLUE_REPO_DIR}" ]]; then
    echo "MambaGlue repo checkout is missing: ${MAMBAGLUE_REPO_DIR}" >&2
    return 1
  fi
  if [[ ! -f "${MAMBAGLUE_WEIGHTS_PATH}" ]]; then
    echo "MambaGlue checkpoint is missing: ${MAMBAGLUE_WEIGHTS_PATH}" >&2
    return 1
  fi

  local check_cmd=()
  if [[ "${MAMBAGLUE_RUNTIME_MODE}" == "workspace" ]]; then
    if [[ -n "${MAMBAGLUE_PYTHON}" ]]; then
      echo "MambaGlue defaults to the workspace runtime. Unset MAMBAGLUE_PYTHON or switch MAMBAGLUE_RUNTIME_MODE=matcher intentionally." >&2
      return 1
    fi
    activate_workspace_cuda_runtime
    check_cmd=(uv run python -u)
  else
    if [[ -z "${MAMBAGLUE_PYTHON}" ]]; then
      echo "MambaGlue matcher runtime requires MAMBAGLUE_PYTHON when MAMBAGLUE_RUNTIME_MODE=${MAMBAGLUE_RUNTIME_MODE}." >&2
      return 1
    fi
    check_cmd=("${MAMBAGLUE_PYTHON}" -u)
  fi

  "${check_cmd[@]}" - <<'PY'
import importlib.util
import os
import sys

repo_dir = os.environ["MAMBAGLUE_REPO_DIR"]
if repo_dir not in sys.path:
    sys.path.insert(0, repo_dir)

missing = [name for name in ("mambaglue", "mamba_ssm", "wildlife_tools") if importlib.util.find_spec(name) is None]
if missing:
    message = "MambaGlue runtime is missing required modules: " + ", ".join(missing) + "."
    if "wildlife_tools" in missing:
        message += (
            " This audit uses wildlife_tools-backed feature extractors, so the legacy matcher-py38 env is not a "
            "valid default for MambaGlue."
        )
    if "mamba_ssm" in missing:
        message += " Install state-spaces/mamba into the same env as torch before running MambaGlue."
    raise SystemExit(message)
PY
}

wait_for_control_run() {
  local run_dir="$1"
  local timeout_seconds="${CONTROL_WAIT_TIMEOUT_SECONDS:-86400}"
  local start_ts
  start_ts="$(date +%s)"
  while true; do
    if [[ -f "${run_dir}/_status/done.ok" ]]; then
      return 0
    fi
    if [[ -f "${run_dir}/_status/done.fail" ]]; then
      echo "Control run failed: ${run_dir}" >&2
      return 1
    fi
    if (( $(date +%s) - start_ts >= timeout_seconds )); then
      echo "Timed out waiting for control run: ${run_dir}" >&2
      return 1
    fi
    sleep 60
  done
}

wait_for_cache_ready() {
  local cache_dir="$1"
  local control_run_dir="${2:-}"
  local timeout_seconds="${CACHE_WAIT_TIMEOUT_SECONDS:-86400}"
  local start_ts
  start_ts="$(date +%s)"
  while true; do
    if [[ -f "${cache_dir}/done.ok" ]]; then
      return 0
    fi
    if [[ -n "${control_run_dir}" && -f "${control_run_dir}/_status/done.fail" ]]; then
      echo "Control run failed before preprocessing cache became ready: ${control_run_dir}" >&2
      return 1
    fi
    if (( $(date +%s) - start_ts >= timeout_seconds )); then
      echo "Timed out waiting for preprocessing cache: ${cache_dir}" >&2
      return 1
    fi
    sleep 60
  done
}

if [[ "${SLURM_ARRAY_TASK_ID}" == "0" ]]; then
  echo "Task 0 uses the workspace Torch runtime without the matcher CUDA module."
  run_workspace_python \
    experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/scripts/build_preprocessed_cache.py \
    --config "${CONFIG_PATH}" \
    --output-dir "${PREPROCESSED_CACHE_DIR}" \
    --protocol full_labeled_train \
    --seg-device-override "${PREPROCESS_SEG_DEVICE}" \
    "${EXTRA_ARGS[@]}"
else
  echo "Matcher task uses ${MATCHER_CUDA_MODULE} at ${MATCHER_CUDA_HOME}."
  if [[ "${SLURM_ARRAY_TASK_ID}" == "1" ]]; then
    validate_mambaglue_runtime
  fi
  wait_for_cache_ready "${PREPROCESSED_CACHE_DIR}" "${CONTROL_RUN_DIR}"
fi

AUDIT_EXTRA_ARGS=("${EXTRA_ARGS[@]}")
if [[ "${SLURM_ARRAY_TASK_ID}" != "0" ]]; then
  wait_for_control_run "${CONTROL_RUN_DIR}"
  AUDIT_EXTRA_ARGS+=(--control-run-dir "${CONTROL_RUN_DIR}")
fi

run_audit_python \
  experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/scripts/run_matcher_shortlist_audit.py \
  --config "${CONFIG_PATH}" \
  --output-dir "${RUN_DIR}" \
  --protocol full_labeled_train \
  --b-values 300 \
  --preprocessed-cache-dir "${PREPROCESSED_CACHE_DIR}" \
  "${AUDIT_EXTRA_ARGS[@]}"

echo "End time: $(date)"
