#!/usr/bin/env bash
set -euo pipefail

EXPERIMENT_DIR="${1:-}"
ARTIFACTS_DIR="${2:-}"

if [[ -z "${EXPERIMENT_DIR}" ]]; then
    echo "Usage: _analyze_experiment.sh <experiment_dir> [artifacts_dir]" >&2
    exit 1
fi

if [[ ! -d "${EXPERIMENT_DIR}" ]]; then
    echo "Experiment directory not found: ${EXPERIMENT_DIR}" >&2
    exit 1
fi

if [[ -z "${ARTIFACTS_DIR}" ]]; then
    ARTIFACTS_DIR="${EXPERIMENT_DIR}/artifacts"
fi

ANALYSIS_TAG="${SLURM_JOB_ID:-$(date +%Y%m%d-%H%M%S)}"
ANALYSIS_OUT="${EXPERIMENT_DIR}/analysis-${ANALYSIS_TAG}.md"

RESULT_JSONS=()
if [[ -d "${ARTIFACTS_DIR}" ]]; then
    shopt -s nullglob
    json_files=("${ARTIFACTS_DIR}"/*.json)
    shopt -u nullglob

    results=()
    for file in "${json_files[@]}"; do
        if [[ "${file}" != *_timing.json ]]; then
            results+=("${file}")
        fi
    done

    if ((${#results[@]} > 0)); then
        mapfile -t RESULT_JSONS < <(ls -t "${results[@]}")
    fi
fi

if ((${#RESULT_JSONS[@]} == 0)); then
    {
        echo "# Analysis: $(basename "${EXPERIMENT_DIR}")"
        echo
        echo "No results JSON found in ${ARTIFACTS_DIR}."
    } > "${ANALYSIS_OUT}"
    echo "[analysis] No results JSON found; wrote ${ANALYSIS_OUT}"
    exit 0
fi

PROPOSAL_FILE="${EXPERIMENT_DIR}/proposal.md"
RESULTS_FILE="${EXPERIMENT_DIR}/results.md"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../" && pwd)"

if command -v opencode >/dev/null 2>&1; then
    opencode_args=(run --command analyze-experiment)
    if [[ -f "${PROPOSAL_FILE}" ]]; then
        opencode_args+=(--file "${PROPOSAL_FILE}")
    fi
    if [[ -f "${RESULTS_FILE}" ]]; then
        opencode_args+=(--file "${RESULTS_FILE}")
    fi
    for result_json in "${RESULT_JSONS[@]}"; do
        opencode_args+=(--file "${result_json}")
    done
    opencode_args+=(-- "${EXPERIMENT_DIR}")

    ANALYSIS_TMP="${ANALYSIS_OUT}.tmp"
    if (
        cd "${REPO_ROOT}"
        OPENCODE_CONFIG_DIR="${REPO_ROOT}/.opencode" \
            OPENCODE_DISABLE_TERMINAL_TITLE=1 \
            opencode "${opencode_args[@]}"
    ) > "${ANALYSIS_TMP}" 2>&1; then
        mv "${ANALYSIS_TMP}" "${ANALYSIS_OUT}"
        echo "[analysis] Wrote ${ANALYSIS_OUT} via opencode"
        exit 0
    fi

    rm -f "${ANALYSIS_TMP}"
    echo "[analysis] opencode failed; trying claude if available" >&2
fi

if command -v claude >/dev/null 2>&1; then
    prompt="Analyze the experiment in ${EXPERIMENT_DIR}. Use proposal.md and results.md for context, and summarize metrics from all results JSONs in artifacts. Provide Summary, Metrics table, Observations, Confounders, and Next Steps."

    (
        cd "${REPO_ROOT}"
        claude -p "${prompt}" \
            --allowedTools "Read" \
            --add-dir "${EXPERIMENT_DIR}"
    ) > "${ANALYSIS_OUT}" 2>&1

    echo "[analysis] Wrote ${ANALYSIS_OUT} via claude"
    exit 0
fi

{
    echo "# Analysis: $(basename "${EXPERIMENT_DIR}")"
    echo
    echo "No opencode or claude CLI found on this node."
} > "${ANALYSIS_OUT}"

echo "[analysis] No AI CLI found; wrote ${ANALYSIS_OUT}"
