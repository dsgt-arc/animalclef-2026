#!/bin/bash
#SBATCH -J ac26-sal17-kcal
#SBATCH -A animalsclef
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH -t 00:20:00
#SBATCH -p b.q
#SBATCH -o /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/002-salamander-a0-kornia-calibration-ladder/slurm-launch-%j.out
#SBATCH -e /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/002-salamander-a0-kornia-calibration-ladder/slurm-launch-%j.err

set -euxo pipefail

cd /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization

RUN_DIR="experiments/06-calibration/002-salamander-a0-kornia-calibration-ladder"
export PHASE="ari_kornia"
export RUNNER_KIND="${RUNNER_KIND:-run}"
export BUDGET_BRANCH="${BUDGET_BRANCH:-selected}"
export EXPERIMENT_PREFIX="${EXPERIMENT_PREFIX:-004-sal17kraw}"
export MATCH_SCORE_MODE="${MATCH_SCORE_MODE:-matches}"
export UNCALIBRATED_LOCAL_NORMALIZATION="${UNCALIBRATED_LOCAL_NORMALIZATION:-none}"
export CALIBRATION_METHODS_CSV="${CALIBRATION_METHODS_CSV:-platt,isotonic}"
export SAVE_DIR_ROOT="${SAVE_DIR_ROOT:-${RUN_DIR}/artifacts/runs}"
export ART_DIR="${ART_DIR:-${RUN_DIR}/artifacts/launches/ari_kornia-${RUNNER_KIND}}"
export GENERATED_CONFIG_DIR="${GENERATED_CONFIG_DIR:-${ART_DIR}/generated_configs}"
export SELECTED_VARIANTS_FILE="${SELECTED_VARIANTS_FILE:-${ART_DIR}/selected_variants.tsv}"
export SUBMITTED_JOBS_FILE="${SUBMITTED_JOBS_FILE:-${ART_DIR}/submitted_jobs.tsv}"
export LAUNCH_MANIFEST_PATH="${LAUNCH_MANIFEST_PATH:-${ART_DIR}/launch_manifest.json}"

exec bash experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/submit_selected_phase.sbatch
