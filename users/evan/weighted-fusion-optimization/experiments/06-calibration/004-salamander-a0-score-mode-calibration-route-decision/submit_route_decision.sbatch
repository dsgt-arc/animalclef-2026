#!/bin/bash
#SBATCH -J ac26-sal20-route
#SBATCH -A animalsclef
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH -t 00:20:00
#SBATCH -p b.q
#SBATCH -o /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/004-salamander-a0-score-mode-calibration-route-decision/slurm-launch-%j.out
#SBATCH -e /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/004-salamander-a0-score-mode-calibration-route-decision/slurm-launch-%j.err

set -euxo pipefail

cd /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization

RUN_DIR="experiments/06-calibration/004-salamander-a0-score-mode-calibration-route-decision"
CHANNEL_NAME="${CHANNEL_NAME:?Set CHANNEL_NAME, e.g. wt_aliked_lg or wt_disk_lg}"
SCORE_ROUTE="${SCORE_ROUTE:?Set SCORE_ROUTE to ratio or raw}"
CAL_METHOD="${CAL_METHOD:?Set CAL_METHOD to platt or isotonic}"

case "${SCORE_ROUTE}" in
  ratio)
    export EXPERIMENT_PREFIX="${EXPERIMENT_PREFIX:-004-sal20ratio}"
    export MATCH_SCORE_MODE="${MATCH_SCORE_MODE:-}"
    export UNCALIBRATED_LOCAL_NORMALIZATION="${UNCALIBRATED_LOCAL_NORMALIZATION:-}"
    ;;
  raw)
    export EXPERIMENT_PREFIX="${EXPERIMENT_PREFIX:-004-sal20raw}"
    export MATCH_SCORE_MODE="${MATCH_SCORE_MODE:-matches}"
    export UNCALIBRATED_LOCAL_NORMALIZATION="${UNCALIBRATED_LOCAL_NORMALIZATION:-none}"
    ;;
  *)
    echo "Unsupported SCORE_ROUTE: ${SCORE_ROUTE}. Use ratio or raw." >&2
    exit 1
    ;;
esac

case "${CAL_METHOD}" in
  platt|isotonic)
    ;;
  *)
    echo "Unsupported CAL_METHOD: ${CAL_METHOD}. Use platt or isotonic." >&2
    exit 1
    ;;
esac

CHANNEL_SLUG="${CHANNEL_NAME//_/-}"
RUN_NAME="${EXPERIMENT_PREFIX}-k300_b300-ari_wt-${CHANNEL_SLUG}-cal-${CAL_METHOD}"
LAUNCH_KEY="${SCORE_ROUTE}-${CHANNEL_NAME}-${CAL_METHOD}"

export PHASE="ari_wt"
export RUNNER_KIND="${RUNNER_KIND:-run}"
export BUDGET_BRANCH="${BUDGET_BRANCH:-selected}"
export CHANNEL_NAMES_CSV="${CHANNEL_NAME}"
export CALIBRATION_METHODS_CSV="${CAL_METHOD}"
export CONFIG_NAMES_CSV="${RUN_NAME}"
export SAVE_DIR_ROOT="${SAVE_DIR_ROOT:-${RUN_DIR}/artifacts/runs}"
export ART_DIR="${ART_DIR:-${RUN_DIR}/artifacts/launches/${LAUNCH_KEY}-${RUNNER_KIND}}"
export GENERATED_CONFIG_DIR="${GENERATED_CONFIG_DIR:-${ART_DIR}/generated_configs}"
export SELECTED_VARIANTS_FILE="${SELECTED_VARIANTS_FILE:-${ART_DIR}/selected_variants.tsv}"
export SUBMITTED_JOBS_FILE="${SUBMITTED_JOBS_FILE:-${ART_DIR}/submitted_jobs.tsv}"
export LAUNCH_MANIFEST_PATH="${LAUNCH_MANIFEST_PATH:-${ART_DIR}/launch_manifest.json}"

exec bash experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/submit_selected_phase.sbatch
