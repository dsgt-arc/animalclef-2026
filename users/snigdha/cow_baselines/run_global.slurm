#!/bin/bash
#SBATCH --job-name=cow-global
#SBATCH --account=paceship-dsgt_clef2026
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --gres=gpu:1
#SBATCH --time=2:00:00
#SBATCH --partition=gpu-v100
#SBATCH --qos=embers
#SBATCH --output=/storage/home/hcoda1/4/spalamari3/dsgt-arc/animalclef-2026/users/snigdha/cow_baselines/logs/global-%j.out
#SBATCH --error=/storage/home/hcoda1/4/spalamari3/dsgt-arc/animalclef-2026/users/snigdha/cow_baselines/logs/global-%j.err

# 1. Ensure logs directory exists
mkdir -p /storage/home/hcoda1/4/spalamari3/dsgt-arc/animalclef-2026/users/snigdha/cow_baselines/logs

# 2. Navigate to script location
cd /storage/home/hcoda1/4/spalamari3/dsgt-arc/animalclef-2026/users/snigdha/cow_baselines

# 3. ACTIVATE the virtual environment explicitly
source /storage/home/hcoda1/4/spalamari3/scratch/venvs/research-env/bin/activate

# 4. Execute using the environment's python
python3 cow_global.py \
    --data-root /storage/home/hcoda1/4/spalamari3/scratch/Cows \
    --extractor clip-vit-b-32
