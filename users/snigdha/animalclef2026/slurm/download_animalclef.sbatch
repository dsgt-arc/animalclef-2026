#!/bin/bash
#SBATCH --job-name=animalclef-download
#SBATCH --account=paceship-dsgt_clef2026
#SBATCH --partition=gpu-v100
#SBATCH --qos=embers
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=/storage/home/hcoda1/4/spalamari3/scratch/AnimalCLEF2026/download.%j.log
#SBATCH --error=/storage/home/hcoda1/4/spalamari3/scratch/AnimalCLEF2026/download.%j.err

TARGET=/storage/home/hcoda1/4/spalamari3/scratch/AnimalCLEF2026
mkdir -p "$TARGET"
cd "$TARGET"

# clear proxy only for the download command
HTTP_PROXY= HTTPS_PROXY= http_proxy= https_proxy= kaggle competitions download -c animal-clef-2026 -p . || { echo "kaggle download failed"; exit 2; }

# unzip archives (no overwrite)
for f in *.zip; do [ -f "$f" ] && unzip -n "$f"; done

# diagnostics
du -sh "$TARGET"
ls -lh "$TARGET" | sed -n '1,200p'
