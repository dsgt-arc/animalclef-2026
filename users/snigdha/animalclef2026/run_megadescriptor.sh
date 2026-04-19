#!/usr/bin/env bash
set -euo pipefail

# Run feature extraction then kNN evaluation locally or in SLURM job
SCRATCHDIR=${SCRATCHDIR:-$HOME/scratch/animalclef-2026}
OUTDIR=${OUTDIR:-$PWD/artifacts/mega}
mkdir -p "$OUTDIR"

python src/extract_megadescriptor.py --data-root "$SCRATCHDIR" --out-dir "$OUTDIR" --extractor megadescriptor-l-384 --img-size 384 --batch-size 32
python src/knn_calibrate.py --emb "$OUTDIR/embeddings.npy" --paths "$OUTDIR/paths.txt" --k 1 --out "$OUTDIR/knn_results.json"

echo "Done. Results in $OUTDIR/knn_results.json"
