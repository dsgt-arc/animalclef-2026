#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-${HOME}/scratch/animalclef-2026/.venv}"
export UV_LINK_MODE="${UV_LINK_MODE:-copy}"
export UV_COMPILE_BYTECODE="${UV_COMPILE_BYTECODE:-1}"
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-${HOME}/scratch/animalclef-2026/.pycache}"
export HF_HOME="${HF_HOME:-${HOME}/scratch/animalclef-2026/.cache/huggingface}"
export TORCH_HOME="${TORCH_HOME:-${HOME}/scratch/animalclef-2026/.cache/torch}"

mkdir -p "${PYTHONPYCACHEPREFIX}" "${HF_HOME}" "${TORCH_HOME}"

if [[ ! -x "${UV_PROJECT_ENVIRONMENT}/bin/python" ]]; then
    uv sync --frozen
fi

exec "${UV_PROJECT_ENVIRONMENT}/bin/python" "${ROOT_DIR}/scripts/global+fusion.py" "$@"
