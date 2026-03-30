#!/bin/bash
#SBATCH --job-name=04-rg-005
#SBATCH --output=/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/005-local-scaling-affinity-sweep/artifacts/slurm-%j.out
#SBATCH --error=/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/005-local-scaling-affinity-sweep/artifacts/slurm-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=0:05:00
#SBATCH --partition=b.q

set -euo pipefail

echo "005-local-scaling-affinity-sweep is intentionally blocked."
echo "Implement retrieval.affinity local-scaling support in the pipeline before submitting this job."
echo "Planned config stubs:"
echo "  - raw-affinity-control"
echo "  - local-scaling-k05"
echo "  - local-scaling-k10"
echo "  - local-scaling-k20"
exit 1
