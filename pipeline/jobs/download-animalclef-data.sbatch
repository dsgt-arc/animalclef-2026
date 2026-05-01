#!/bin/bash
#SBATCH --job-name=animalclef-data
#SBATCH --account=paceship-clef2026_animalclef
#SBATCH -p cpu-small
#SBATCH -N1 -n1 --cpus-per-task=4 --mem=32G
#SBATCH -t04:00:00 -qinferno
#SBATCH --output=logs/animalclef-data-%j.out

set -euo pipefail

PIPELINE_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$PIPELINE_DIR"
mkdir -p logs

DATA_ROOT="${DATA_ROOT:-$(realpath ~/scratch/animalclef-2026/data/animal-clef-2026)}"
mkdir -p "$DATA_ROOT" ~/scratch/.cache/uv

export UV_CACHE_DIR="${UV_CACHE_DIR:-$(realpath ~/scratch/.cache/uv)}"
export UV_LINK_MODE=copy
export UV_PYTHON="${UV_PYTHON:-3.12}"

module load python/3.12.5
module load uv/0.9.17

echo "=============================================="
echo "Job: animalclef-data"
echo "=============================================="
hostname
date
echo "DATA_ROOT: $DATA_ROOT"
echo "UV_CACHE_DIR: $UV_CACHE_DIR"
echo ""

test -f ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json

echo "Downloading AnimalCLEF 2026 Kaggle competition data..."
HTTP_PROXY= HTTPS_PROXY= http_proxy= https_proxy= \
    uvx --python "$UV_PYTHON" --from kaggle kaggle competitions download \
    -c animal-clef-2026 \
    -p "$DATA_ROOT"

echo ""
echo "Unzipping archives without overwriting existing files..."
shopt -s nullglob
for archive in "$DATA_ROOT"/*.zip; do
    echo "unzip -n $archive"
    unzip -n "$archive" -d "$DATA_ROOT"
done

echo ""
echo "Dataset root diagnostics:"
du -sh "$DATA_ROOT" || true
find "$DATA_ROOT" -maxdepth 2 -type f \( -name metadata.csv -o -name sample_submission.csv \) -print
find "$DATA_ROOT" -maxdepth 2 -type d | sed -n '1,80p'
ls -lh "$DATA_ROOT" | sed -n '1,120p'

if [ ! -f "$DATA_ROOT/metadata.csv" ]; then
    echo "ERROR: metadata.csv is not at DATA_ROOT=$DATA_ROOT"
    echo "If Kaggle unpacked a nested directory, set DATA_DIR to that nested root or normalize the layout."
    exit 3
fi

if [ ! -f "$DATA_ROOT/sample_submission.csv" ]; then
    echo "ERROR: sample_submission.csv is not at DATA_ROOT=$DATA_ROOT"
    exit 4
fi

echo ""
echo "AnimalCLEF data download complete."
date
