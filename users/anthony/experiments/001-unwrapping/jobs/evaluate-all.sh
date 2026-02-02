#!/bin/bash
# Submit parallel evaluation jobs for each condition, then a merge job.
# Usage: bash jobs/evaluate-all.sh

set -e

cd "$(dirname "$0")/.."

echo "Submitting evaluation jobs..."

ID_BASELINE=$(sbatch --parsable --export=CONDITION=baseline jobs/evaluate.sbatch)
echo "  baseline: $ID_BASELINE"

ID_LAPLACIAN=$(sbatch --parsable --export=CONDITION=laplacian jobs/evaluate.sbatch)
echo "  laplacian: $ID_LAPLACIAN"

ID_LSCM=$(sbatch --parsable --export=CONDITION=lscm jobs/evaluate.sbatch)
echo "  lscm: $ID_LSCM"

# Merge job: lightweight, no GPU, runs after all 3 complete
RESULTS_DIR="$(realpath ~/scratch/animalclef-2026/artifacts/001-unwrapping/results)"
ID_MERGE=$(sbatch --parsable \
    --dependency="afterok:${ID_BASELINE}:${ID_LAPLACIAN}:${ID_LSCM}" \
    --job-name=001-eval-merge \
    --account=paceship-dsgt_clef2026 \
    -N1 -n1 --cpus-per-task=1 --mem-per-cpu=4G \
    -t30 -qinferno \
    --output=logs/slurm-merge-%j.out \
    --wrap="
cd /storage/home/hcoda1/8/amiyaguchi3/arc/animalclef-2026/users/anthony/experiments/001-unwrapping
export UV_PROJECT_ENVIRONMENT=\${TMPDIR}/\${SLURM_JOB_ID}/.venv
export UV_LINK_MODE=copy
uv sync
uv run python scripts/evaluate.py merge --results-dir ${RESULTS_DIR}
")
echo "  merge: $ID_MERGE (depends on $ID_BASELINE, $ID_LAPLACIAN, $ID_LSCM)"

echo ""
echo "All jobs submitted. Monitor with: squeue -u \$USER"
