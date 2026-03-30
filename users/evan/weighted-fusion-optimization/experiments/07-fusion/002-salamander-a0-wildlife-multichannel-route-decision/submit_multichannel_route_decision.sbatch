#!/bin/bash
#SBATCH -J ac26-sal21-multi
#SBATCH -A animalsclef
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH -t 00:20:00
#SBATCH -p b.q
#SBATCH -o /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision/slurm-launch-%j.out
#SBATCH -e /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision/slurm-launch-%j.err

set -euxo pipefail

cd /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization

RUN_DIR="experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision"
SCORE_ROUTE="${SCORE_ROUTE:?Set SCORE_ROUTE to ratio or raw}"
RUNNER_KIND="${RUNNER_KIND:-cross_val}"

export CHANNEL_NAMES_CSV="${CHANNEL_NAMES_CSV:-wt_aliked_lg,wt_disk_lg,wt_sift_lg,wt_superpoint_lg}"
export CALIBRATION_METHODS_CSV="${CALIBRATION_METHODS_CSV:-platt}"
export FUSION_METHODS_CSV="${FUSION_METHODS_CSV:-equal_average,powell_linear}"
export RUNNER_KIND
export BUDGET_BRANCH="${BUDGET_BRANCH:-selected}"
export CONFIG_NAMES_CSV="${CONFIG_NAMES_CSV:-}"

case "${SCORE_ROUTE}" in
  ratio)
    export EXPERIMENT_PREFIX="${EXPERIMENT_PREFIX:-002-sal21ratio}"
    export MATCH_SCORE_MODE="${MATCH_SCORE_MODE:-}"
    export UNCALIBRATED_LOCAL_NORMALIZATION="${UNCALIBRATED_LOCAL_NORMALIZATION:-}"
    ;;
  raw)
    export EXPERIMENT_PREFIX="${EXPERIMENT_PREFIX:-002-sal21raw}"
    export MATCH_SCORE_MODE="${MATCH_SCORE_MODE:-matches}"
    export UNCALIBRATED_LOCAL_NORMALIZATION="${UNCALIBRATED_LOCAL_NORMALIZATION:-none}"
    ;;
  *)
    echo "Unsupported SCORE_ROUTE: ${SCORE_ROUTE}. Use ratio or raw." >&2
    exit 1
    ;;
esac

case "${RUNNER_KIND}" in
  cross_val)
    export SAVE_DIR_ROOT="${SAVE_DIR_ROOT:-${RUN_DIR}/artifacts/cross_val}"
    ;;
  run)
    export SAVE_DIR_ROOT="${SAVE_DIR_ROOT:-${RUN_DIR}/artifacts/runs}"
    ;;
  *)
    echo "Unsupported RUNNER_KIND: ${RUNNER_KIND}. Use cross_val or run." >&2
    exit 1
    ;;
esac

export PHASE="finalist_fusion"
export ART_DIR="${ART_DIR:-${RUN_DIR}/artifacts/launches/${SCORE_ROUTE}-${RUNNER_KIND}}"
export GENERATED_CONFIG_DIR="${GENERATED_CONFIG_DIR:-${ART_DIR}/generated_configs}"
export SELECTED_VARIANTS_FILE="${SELECTED_VARIANTS_FILE:-${ART_DIR}/selected_variants.tsv}"
export SUBMITTED_JOBS_FILE="${SUBMITTED_JOBS_FILE:-${ART_DIR}/submitted_jobs.tsv}"
export LAUNCH_MANIFEST_PATH="${LAUNCH_MANIFEST_PATH:-${ART_DIR}/launch_manifest.json}"

exec bash experiments/07-fusion/001-salamander-a0-finalist-fusion/submit_finalist_fusion.sbatch
