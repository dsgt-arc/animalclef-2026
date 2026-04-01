# CLAUDE.md

## Working Directory

Always `cd` to this experiment root before running commands:
```
/storage/project/ps-dsgt_clef2026-0/amiyaguchi3/animalclef-2026/users/anthony/experiments/009-super-resolution-reid
```

## Architecture

Super-resolution preprocessing experiment for wildlife re-ID. Two tracks:

- **Track A (SeaTurtleID2022)**: upscale sub-128px images to recover resolution
- **Track B (LynxID2025)**: enhance all images to sharpen spots/denoise IR grain

```
009-super-resolution-reid/
  scripts/
    profile_resolution.py   ← Phase 1: resolution histograms (done)
    apply_sr.py             ← Phase 2a: DRCT SR via spandrel
    extract_embeddings.py   ← Phase 2b: MegaDescriptor-L-384 embeddings
    evaluate_sr.py          ← Phase 2c: ARI, Rank-1/5, identity confusion
    benchmark_sr.py         ← Phase 3: degradation-aware PSNR/SSIM benchmark
  jobs/
    profile.sbatch          ← CPU-only, 30min
    apply-sr.sbatch         ← GPU, 2hr (default: 200 images/track)
    extract.sbatch          ← GPU, 2hr
    evaluate.sbatch         ← CPU-only, 30min
    benchmark.sbatch        ← GPU, ~90min (Phase 3)
  artifacts/
    resolution-profile/     ← Phase 1 outputs (resolution_stats.csv, histograms)
    weights/                ← DRCT/HAT model weights (auto-downloaded from HF)
    sr-images/              ← SR outputs + manifest.csv
    embeddings/             ← .npz files (original + SR embeddings)
    benchmark/              ← Phase 3 outputs (results.csv, summary.csv, sample_grid.png)
```

## SLURM Jobs

All compute must run via sbatch. Never run on login node.

```bash
# Phase 1 (done)
sbatch jobs/profile.sbatch

# Phase 2 — chain with dependencies
SR_JOB=$(sbatch --parsable jobs/apply-sr.sbatch)
EXT_JOB=$(sbatch --parsable --dependency=afterok:$SR_JOB jobs/extract.sbatch)
sbatch --dependency=afterok:$EXT_JOB jobs/evaluate.sbatch

# Override defaults
sbatch jobs/apply-sr.sbatch --max-images 0      # all images
sbatch jobs/apply-sr.sbatch --track turtle       # turtle only
sbatch jobs/apply-sr.sbatch --max-images 500     # larger subset

# Phase 3: degradation benchmark
sbatch jobs/benchmark.sbatch
```

## Phases

- **Phase 1** (done): Resolution profiling across all datasets
- **Phase 2** (done, negative result): SR preprocessing → MegaDescriptor embeddings → ARI/Rank-1
  - SR has no meaningful effect on re-ID metrics (384px backbone bottleneck)
- **Phase 3**: Degradation-aware SR quality benchmark on turtles
  - 200 stratified high-res images, 6 degradation types, 3 target sizes
  - Measures PSNR/SSIM to quantify how well DRCT recovers turtle-specific detail
  - Tests whether degradation model matters (bicubic vs JPEG vs blur vs noise)

## Data

- Competition data: `~/scratch/animalclef-2026/data/animal-clef-2026/`
- Metadata: `metadata.csv` with columns `image_id, identity, path, dataset, split, orientation`
- SeaTurtleID2022: 11k images, 16-2144px, 33.6% of train <128px
- LynxID2025: 3.9k images, 145-5795px, quality issues from IR/night camera traps

## Dependencies

- **spandrel**: unified loader for SR model weights (DRCT, HAT)
- **wildlife-tools**: `DeepFeatures` + `WildlifeDataset` for embedding extraction
- **timm**: MegaDescriptor-L-384 backbone
- **scikit-image**: PSNR/SSIM metrics (Phase 3)
- Weights auto-download from HuggingFace on first run
