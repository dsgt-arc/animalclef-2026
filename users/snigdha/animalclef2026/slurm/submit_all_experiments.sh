#!/usr/bin/env bash
# Submit one SLURM job per experiment (E0–E8).
# Each job shares the embedding cache on disk so Mega/Miew embeddings
# extracted by E0/E1 are reused by later experiments automatically.
#
# Usage:
#   bash slurm/submit_all_experiments.sh            # submit E0-E8
#   bash slurm/submit_all_experiments.sh E0 E1 E2   # submit specific experiments
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SBATCH="${SCRIPT_DIR}/run_experiment_grid.sbatch"

EXPERIMENTS=("${@:-E0 E1 E2 E3 E4 E5 E6 E7 E8}")
# If no args given, default to full list
if [ $# -eq 0 ]; then
    EXPERIMENTS=(E0 E1 E2 E3 E4 E5 E6 E7 E8)
fi

mkdir -p "${SCRIPT_DIR}/logs"

echo "Submitting ${#EXPERIMENTS[@]} experiment(s) as a sequential chain..."
PREV_JID=""
for EXP in "${EXPERIMENTS[@]}"; do
    JOB_NAME="ac2026_${EXP}"
    if [ -n "$PREV_JID" ]; then
        DEP="--dependency=afterok:${PREV_JID}"
    else
        DEP=""
    fi
    JID=$(sbatch --job-name="$JOB_NAME" $DEP --export=ALL,EXPERIMENTS="$EXP" "$SBATCH" | awk '{print $NF}')
    echo "  Submitted $EXP → job $JID  (deps: ${PREV_JID:-none})"
    PREV_JID="$JID"
done
echo "Done. Chain submitted. Monitor with: squeue -u $USER"
