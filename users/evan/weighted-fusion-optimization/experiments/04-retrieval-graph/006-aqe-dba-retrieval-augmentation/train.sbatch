#!/bin/bash
#SBATCH --job-name=04-rg-006
#SBATCH --output=/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/006-aqe-dba-retrieval-augmentation/artifacts/slurm-%j.out
#SBATCH --error=/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/006-aqe-dba-retrieval-augmentation/artifacts/slurm-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=0:05:00
#SBATCH --partition=b.q

set -euo pipefail

echo "006-aqe-dba-retrieval-augmentation is intentionally blocked."
echo "Implement retrieval.augmentation AQE/DBA support in the pipeline before submitting this job."
echo "Planned config stubs:"
echo "  - raw-augmentation-control"
echo "  - aqe-top10-alpha3-r1"
echo "  - dba-top10-alpha3-r1"
echo "  - aqe-dba-top10-alpha3-r1"
exit 1
