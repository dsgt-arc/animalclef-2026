#!/bin/bash

ac_workspace_root() {
  local script_dir
  script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  cd "${script_dir}/../.." && pwd
}

ac_status_python() {
  local workspace_root
  workspace_root="${AC_WORKSPACE_ROOT:-$(ac_workspace_root)}"
  PYTHONPATH="${workspace_root}/src${PYTHONPATH:+:${PYTHONPATH}}" \
    python3 -m animalclef_pipeline.runtime_status "$@"
}

ac_is_truthy() {
  case "$(printf '%s' "${1:-}" | tr '[:upper:]' '[:lower:]')" in
    1|true|yes|on)
      return 0
      ;;
  esac
  return 1
}

ac_status_init() {
  export AC_RUN_DIR="$1"
  export AC_EXPERIMENT_NAME="$2"
  export AC_CONFIG_PATH="${3:-}"
  export AC_WORKSPACE_ROOT="${AC_WORKSPACE_ROOT:-$(ac_workspace_root)}"
  export AC_STATUS_DIR="${AC_RUN_DIR}/_status"
  export AC_HEARTBEAT_INTERVAL_SECONDS="${AC_HEARTBEAT_INTERVAL_SECONDS:-300}"
  export AC_CODEX_AUTO_REVIEW="${AC_CODEX_AUTO_REVIEW:-0}"
  export AC_CODEX_BIN="${AC_CODEX_BIN:-codex}"
  export AC_CODEX_REVIEW_SCRIPT="${AC_CODEX_REVIEW_SCRIPT:-${AC_WORKSPACE_ROOT}/scripts/monitor/codex_review_finished_job.py}"
  export AC_CODEX_OUTPUT_SCHEMA="${AC_CODEX_OUTPUT_SCHEMA:-${AC_WORKSPACE_ROOT}/schemas/codex/review_result.schema.json}"
  export AC_CODEX_OUTPUT_PATH="${AC_CODEX_OUTPUT_PATH:-${AC_STATUS_DIR}/codex-review.json}"
  export AC_CODEX_MARKDOWN_PATH="${AC_CODEX_MARKDOWN_PATH:-${AC_STATUS_DIR}/codex-review.md}"
  export AC_CODEX_STDOUT_LOG="${AC_CODEX_STDOUT_LOG:-${AC_STATUS_DIR}/codex-review.stdout.log}"
  export AC_CODEX_STDERR_LOG="${AC_CODEX_STDERR_LOG:-${AC_STATUS_DIR}/codex-review.stderr.log}"

  mkdir -p "${AC_RUN_DIR}" "${AC_STATUS_DIR}"
  ac_status_python job-started \
    --output-dir "${AC_RUN_DIR}" \
    --experiment-name "${AC_EXPERIMENT_NAME}" \
    ${AC_CONFIG_PATH:+--config-path="${AC_CONFIG_PATH}"}
}

ac_status_heartbeat_loop() {
  while true; do
    ac_status_python heartbeat \
      --output-dir "${AC_RUN_DIR}" \
      --experiment-name "${AC_EXPERIMENT_NAME}" \
      ${AC_CONFIG_PATH:+--config-path="${AC_CONFIG_PATH}"} \
      --phase "running" \
      --message "SLURM launcher heartbeat"
    sleep "${AC_HEARTBEAT_INTERVAL_SECONDS}"
  done
}

ac_status_start_heartbeat() {
  ac_status_heartbeat_loop &
  export AC_HEARTBEAT_PID="$!"
}

ac_status_run_codex_review() {
  local codex_rc
  local -a cmd

  if ! ac_is_truthy "${AC_CODEX_AUTO_REVIEW:-0}"; then
    return 0
  fi

  if [[ ! -f "${AC_CODEX_REVIEW_SCRIPT}" ]]; then
    echo "Skipping Codex review: review script not found at ${AC_CODEX_REVIEW_SCRIPT}" >&2
    return 0
  fi

  if ! command -v python3 >/dev/null 2>&1; then
    echo "Skipping Codex review: python3 is not available." >&2
    return 0
  fi

  if ! command -v "${AC_CODEX_BIN}" >/dev/null 2>&1; then
    echo "Skipping Codex review: ${AC_CODEX_BIN} is not on PATH." >&2
    return 0
  fi

  cmd=(
    python3
    "${AC_CODEX_REVIEW_SCRIPT}"
    --run-dir "${AC_RUN_DIR}"
    --workspace-root "${AC_WORKSPACE_ROOT}"
    --codex-bin "${AC_CODEX_BIN}"
    --output-path "${AC_CODEX_OUTPUT_PATH}"
    --markdown-path "${AC_CODEX_MARKDOWN_PATH}"
  )
  if [[ -f "${AC_CODEX_OUTPUT_SCHEMA}" ]]; then
    cmd+=(--output-schema "${AC_CODEX_OUTPUT_SCHEMA}")
  fi
  if [[ -n "${AC_CODEX_MODEL:-}" ]]; then
    cmd+=(--model "${AC_CODEX_MODEL}")
  fi

  "${cmd[@]}" >"${AC_CODEX_STDOUT_LOG}" 2>"${AC_CODEX_STDERR_LOG}"
  codex_rc=$?
  if [[ "${codex_rc}" -ne 0 ]]; then
    echo "Codex review failed with exit code ${codex_rc}. See ${AC_CODEX_STDOUT_LOG} and ${AC_CODEX_STDERR_LOG}." >&2
  fi
  return 0
}

ac_status_finish() {
  local exit_code="${1:-$?}"

  if [[ -n "${AC_HEARTBEAT_PID:-}" ]]; then
    kill "${AC_HEARTBEAT_PID}" 2>/dev/null || true
    wait "${AC_HEARTBEAT_PID}" 2>/dev/null || true
  fi

  if [[ "${exit_code}" -eq 0 ]]; then
    if [[ ! -f "${AC_STATUS_DIR}/final.json" ]]; then
      ac_status_python job-final \
        --output-dir "${AC_RUN_DIR}" \
        --experiment-name "${AC_EXPERIMENT_NAME}" \
        ${AC_CONFIG_PATH:+--config-path="${AC_CONFIG_PATH}"} \
        --state "succeeded" \
        --exit-code "${exit_code}" \
        --message "Launcher completed successfully."
    fi
    touch "${AC_STATUS_DIR}/done.ok"
    ac_status_run_codex_review
    return
  fi

  if [[ ! -f "${AC_STATUS_DIR}/final.json" ]]; then
    ac_status_python job-final \
      --output-dir "${AC_RUN_DIR}" \
      --experiment-name "${AC_EXPERIMENT_NAME}" \
      ${AC_CONFIG_PATH:+--config-path="${AC_CONFIG_PATH}"} \
      --state "failed" \
      --exit-code "${exit_code}" \
      --error-type "LauncherExitError" \
      --error-message "Launcher exited with code ${exit_code}."
  fi
  touch "${AC_STATUS_DIR}/done.fail"
  ac_status_run_codex_review
}
