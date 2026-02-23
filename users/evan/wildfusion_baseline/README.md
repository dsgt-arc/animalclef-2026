# WildFusion Baseline Workspace

AnimalCLEF 2026 experiments and code.

## Structure

```
.
├── pyproject.toml             # Package dependencies
├── uv.lock                    # Locked dependencies (uv)
├── README.md                  # Project overview
├── experiments/               # Experiment tracking + job configs
│   └── NNN-name/
│       ├── proposal.md        # Hypothesis and method
│       ├── results.md         # Outcomes (after completion)
│       ├── train.sbatch       # SLURM job script
│       └── artifacts/         # Logs, checkpoints
└── src/
    └── wildfusion_baseline/   # Python package
```

## Quick Start

```bash
# Install dependencies
cd users/evan/wildfusion_baseline
uv sync

# Run an experiment
sbatch experiments/001-megadescriptor-shark-baseline/train.sbatch

# Check job status
squeue -u $USER
```

## Faster Startup (HPC)

Point the project `.venv` to scratch to reduce import startup latency on BeeGFS:

```bash
cd users/evan/wildfusion_baseline

# One-time move + symlink
mv .venv ".venv_beegfs_backup_$(date +%Y%m%d_%H%M%S)"
ln -s ~/scratch/animalclef-2026/.venv .venv

# One-time sync with bytecode precompile
export UV_PROJECT_ENVIRONMENT=~/scratch/animalclef-2026/.venv
export UV_LINK_MODE=copy
export UV_COMPILE_BYTECODE=1
export PYTHONPYCACHEPREFIX=~/scratch/animalclef-2026/.pycache
uv sync --frozen

# Run script
scripts/run_global_fusion.sh
```

## Check Results
~/scratch/animalclef

## WildFusion Baseline

The `wildfusion-baseline` CLI runs the k-NN and WildFusion pipelines from this project root.

Results are written under the processed dataset directory: `<data_root>/processed/<dataset_slug>/` (default data root is `~/scratch/animalclef`, symlinked at `data/`).

- `results_knn/` for k-NN JSON metrics
- `results_wildfusion/` for WildFusion JSON metrics
- `tuning/` for `tune-mu` JSON outputs
- `*_timing.json` files sit alongside each result file

Token pooling controls for DINOv2/DINOv3:

- `--token-source`: `auto`, `cls`, `cls-meanpatch`, `cls-reg`, `cls-reg-meanpatch`, `prefix`, `prefix-meanpatch`, `patch`, `patch-reg`, `reg`, `all`
- `--token-reduce`: `auto`, `first`, `avg`, `max`, `avgmax`
- `auto` preserves the model defaults (DINOv2 CLS; DINOv3 patch avg).
- `cls` = class token only; `reg` = register tokens only.
- `cls-reg` = class + register tokens (explicit prefix); `prefix` is an alias (on models without registers, prefix == cls).
- `patch-reg` = register + patch tokens; `all` = cls + register + patch tokens.
- `cls-meanpatch` = cls + mean(patch); `cls-reg-meanpatch`/`prefix-meanpatch` = (cls + reg) + mean(patch).
- Token sources that require registers (`reg`, `patch-reg`, `cls-reg`, `cls-reg-meanpatch`) need `dinov2-*-reg4` or DINOv3 extractors.

```bash
# From users/evan/wildfusion_baseline
cd users/evan/wildfusion_baseline
uv sync

# k-NN baseline (global descriptor)
python -m wildfusion_baseline knn \
  --data-root ~/scratch/animalclef \
  --extractor megadescriptor-l-384 --similarity cosine --calibration isotonic \
  --k 1 --train-ratio 0.8 --val-ratio-of-test 0.5 --seed 0

# Token pooling (DINOv3 patch tokens, avg reduction)
python -m wildfusion_baseline knn \
  --data-root ~/scratch/animalclef \
  --extractor dinov3-vitb16 --token-source patch --token-reduce avg \
  --similarity cosine --calibration isotonic \
  --k 1 --train-ratio 0.8 --val-ratio-of-test 0.5 --seed 0

# WildFusion (global + local pipelines)
python -m wildfusion_baseline fusion \
  --data-root ~/scratch/animalclef \
  --priority megadescriptor-l-384 \
  --calibrated megadescriptor-l-384,superpoint-lightglue,disk-lightglue,aliked-lightglue,sift-lightglue,loftr \
  --calibration isotonic --k 1 --budget 300 --mu 0.5 \
  --train-ratio 0.8 --val-ratio-of-test 0.5 --seed 0
```

Note: DINOv2 extractors use timm's model-specific eval transform (518 x 518). Regenerate any cached
DINOv2 features or similarity artifacts that were created with the old 512px resize.

```bash
# Smoke test DINOv2 preprocessing
python -m wildfusion_baseline knn \
  --data-root ~/scratch/animalclef \
  --dataset WhaleSharkID \
  --extractor dinov2-vitb14 --similarity cosine \
  --k 1 --train-ratio 0.8 --val-ratio-of-test 0.5 --seed 0 \
  --max-identities 5 --max-images 1 --num-workers 4

# DINOv2 register tokens (requires reg4 extractor)
python -m wildfusion_baseline knn \
  --data-root ~/scratch/animalclef \
  --dataset WhaleSharkID \
  --extractor dinov2-vitb14-reg4 --token-source reg --token-reduce avg \
  --similarity cosine --calibration isotonic \
  --k 1 --train-ratio 0.8 --val-ratio-of-test 0.5 --seed 0 \
  --max-identities 5 --max-images 1 --num-workers 4
```

```bash
# Dataset aliases (examples; GZGC lives at data/giraffezebraid/)
python -m wildfusion_baseline knn --dataset gzgc --use-bbox --extractor megadescriptor-l-384 --similarity cosine
python -m wildfusion_baseline fusion --dataset whaleshark --use-bbox --priority megadescriptor-l-384 --calibrated megadescriptor-l-384,superpoint-lightglue

# Check valid extractor/similarity combos
python -m wildfusion_baseline list-combinations
python -m wildfusion_baseline validate megadescriptor-l-384 cosine
python -m wildfusion_baseline validate dinov3-vitb16 cosine --token-source patch --token-reduce avg

# Tune mu for local pipelines
python -m wildfusion_baseline tune-mu \
  --data-root ~/scratch/animalclef \
  --use-bbox \
  --pipelines superpoint-lightglue,disk-lightglue,aliked-lightglue,sift-lightglue,loftr \
  --mu-grid 0.2,0.4,0.5,0.6,0.8 \
  --train-ratio 0.8 --val-ratio-of-test 0.5 --seed 0

# SAM3 masks (bbox + text prompts)
uv sync --extra sam3

# Next steps: precompute SAM3 masks
python -m wildfusion_baseline sam3-masks \
  --data-root ~/scratch/animalclef \
  --dataset whaleshark \
  --use-bbox \
  --mask-prompt auto \
  --batch-size 16 --device cuda

python -m wildfusion_baseline sam3-masks \
  --data-root ~/scratch/animalclef \
  --dataset gzgc \
  --use-bbox \
  --mask-prompt auto \
  --batch-size 16 --device cuda

Masks are written under `processed/<dataset_slug>/masks/sam3/<prompt>/bbox/` when `--use-bbox` is enabled.
Use `--mask-mode mask` to keep the bbox crop and black out background pixels.
Use the same `--use-bbox` setting for precompute and training so mask sizes match.

# Next steps: run pipelines with SAM3 masks (black background in bbox crop)
python -m wildfusion_baseline fusion \
  --data-root ~/scratch/animalclef \
  --dataset whaleshark \
  --use-bbox \
  --mask-source sam3 --mask-mode mask \
  --priority megadescriptor-l-384 \
  --calibrated megadescriptor-l-384,superpoint-lightglue,disk-lightglue,aliked-lightglue,sift-lightglue,loftr \
  --calibration isotonic --k 1 --budget 300 --mu 0.5

# Summarize results
python -m wildfusion_baseline summarize \
  --data-root ~/scratch/animalclef --pipeline all --sort-by accuracy
```

## Baseline Comparisons

MegaDescriptor statistics below come from experiment 001; DINOv2/DINOv3/GZGC entries are pending.

| Dataset | BBox | MegaDescriptor-L-384 (Top-1 / ECE) | DINOv2-ViT-B/14 (Top-1 / ECE) | DINOv3-ViT-B/16 (Top-1 / ECE) |
|---------|------|-----------------------------------|-------------------------------|-------------------------------|
| WhaleSharkID | no | 54.35% / 0.0466 | pending | pending |
| WhaleSharkID | yes | 64.58% / 0.0478 | pending | pending |
| GiraffeZebraID (GZGC) | no | pending | pending | pending |
| GiraffeZebraID (GZGC) | yes | pending | pending | pending |

## Creating a New Experiment

1. Copy the template:
   ```bash
   cp -r experiments/000-template experiments/NNN-name
   ```

2. Edit `proposal.md` with your hypothesis

3. Configure `config.yaml` for your experiment

4. Update `train.sbatch` with correct paths and resources

5. Submit: `sbatch experiments/NNN-name/train.sbatch`

6. After completion, fill in `results.md`

## Current Experiments

| ID | Name | Status | Description |
|----|------|--------|-------------|
| 000 | template | - | Template for new experiments |
| 001 | megadescriptor-shark-baseline | completed | MegaDescriptor-L-384 WhaleSharkID baseline |
| 002 | wildfusion-shark-fusion | proposed | WildFusion shark fusion baseline |
| 003 | wildfusion-shark-fusion-bbox | proposed | WildFusion shark fusion baseline (bbox) |
| 004 | megadescriptor-gzgc-baseline | proposed | MegaDescriptor-L-384 GZGC baseline |
| 005 | dinov2-shark-baseline | proposed | DINOv2-ViT-B/14 WhaleSharkID baseline |
| 006 | dinov3-shark-baseline | proposed | DINOv3-ViT-B/16 WhaleSharkID baseline |
| 007 | dinov2-gzgc-baseline | proposed | DINOv2-ViT-B/14 GZGC baseline |
| 008 | dinov3-gzgc-baseline | proposed | DINOv3-ViT-B/16 GZGC baseline |
