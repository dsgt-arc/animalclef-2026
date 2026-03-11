Project scaffold to reproduce the winning AnimalCLEF baseline.

- Data: use the `data/download_data.sh` script to download the competition data to scratch (default: `~/scratch/animalclef-2026`).
-- Env: use `setup_uv.sh` to create/use a uv environment. See that script for the recommended env variables.
- Extract: `bash run_megadescriptor.sh` will run MegaDescriptor feature extraction and a simple k-NN + isotonic calibration evaluation (outputs `artifacts/mega/knn_results.json`).
- Train: `python src/train_baseline.py --data-dir $SCRATCHDIR/dataset` (see `train_baseline.py` help).
- SLURM: `slurm/train_v100.sbatch` is a starting SBATCH script for a single V100 GPU; adjust partition and resources to match PACE (embers).

Notes:
- The AnimalCLEF paper baseline uses `MegaDescriptor-L-384` (pretrained) and `WildFusion` which combines MegaDescriptor with local feature matchers (ALIKED). This scaffold extracts MegaDescriptor embeddings and runs a k‑NN baseline with isotonic calibration as in the paper.
- For full WildFusion (global+local fusion) reuse the existing code in `users/evan/wildfusion_baseline` — I can integrate that into this workflow next if you want.
