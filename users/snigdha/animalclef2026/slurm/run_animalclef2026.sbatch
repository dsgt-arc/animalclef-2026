#!/bin/bash
#SBATCH --job-name=ac2026_mega
#SBATCH --account=paceship-dsgt_clef2026
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --gres=gpu:1
#SBATCH --time=4:00:00
#SBATCH --partition=gpu-v100
#SBATCH --qos=embers
#SBATCH --output=/storage/home/hcoda1/4/spalamari3/dsgt-arc/animalclef-2026/users/snigdha/animalclef2026/slurm/logs/ac2026-%j.out
#SBATCH --error=/storage/home/hcoda1/4/spalamari3/dsgt-arc/animalclef-2026/users/snigdha/animalclef2026/slurm/logs/ac2026-%j.err

module load python/3.11
module load cuda/11.8

source ~/.venvs/research-env/bin/activate

CODE_DIR="/storage/home/hcoda1/4/spalamari3/dsgt-arc/animalclef-2026/users/snigdha/animalclef2026/src"
SCRATCH_DIR="/storage/home/hcoda1/4/spalamari3/scratch/AnimalCLEF2026"

mkdir -p /storage/home/hcoda1/4/spalamari3/dsgt-arc/animalclef-2026/users/snigdha/animalclef2026/slurm/logs

cd "$SCRATCH_DIR"

python "$CODE_DIR/animalclef2026_baseline.py" \
  --data-root "$SCRATCH_DIR" \
  --metadata "$SCRATCH_DIR/metadata.csv" \
  --out "$SCRATCH_DIR/submission.csv" \
  --batch-size 32 \
  --threshold 0.55