# Experiment 006: Horned Lizard Scale Detection

## Working Directory

Always `cd` to this experiment root before running commands:
```
/storage/project/ps-dsgt_clef2026-0/amiyaguchi3/animalclef-2026/users/anthony/experiments/006-horned-lizard-scales
```

## Quick Reference

### CLI
```bash
lizard-scales segment   # Grounded SAM masks (GPU)
lizard-scales detect    # watershed + lattice (CPU)
lizard-scales train     # UNet density map training (GPU)
lizard-scales predict   # tiled inference with TTA (GPU)
lizard-scales evaluate  # P/R/F1 against annotations
lizard-scales diagnose  # summary stats + outlier flagging
lizard-scales visualize # overlay PNGs (CPU)
```

### SLURM Jobs
```bash
sbatch jobs/run-train.sbatch --annotations <path> --tile-metadata <path> --output-dir <path> --target-width 1500 --epochs 500
sbatch jobs/run-predict.sbatch --model <path> --mask-dir artifacts/masks --output-dir <path> --threshold 0.25 --device cuda
sbatch jobs/run-eval.sbatch --model <path> --annotations <path> --tile-metadata <path> --device cuda
```

### Image Data
- Test images: `~/scratch/animalclef-2026/data/animal-clef-2026/images/TexasHornedLizards/test/` (268 images)
- Masks: `artifacts/masks/`

## Annotation Strategy

**Use only annotations from round 04 onward.** Rounds 01-03 used raw (un-normalized)
tiles without context padding and produced noisier annotations. Round-04-only model
(F1=0.653 on unseen images) outperforms the merged model including rounds 01-03
(F1=0.609), confirming that cleaner annotations matter more than quantity.

### Current Annotations (clean, round 04+)
- `artifacts/annotation-round-04/annotations.json` — 218 tiles, 7 images, 2348 points (10x10 grid)
- `artifacts/annotation-round-05/annotations.json` — 27 tiles, 5 images, 2187 points (5x5 grid)

### Annotation Tooling
- **Grid**: 5x5 (prefer over 10x10 — more scales per tile, less class imbalance)
- **Resolution normalization**: `--target-width 1500` (all tiles show scales at consistent pixel size)
- **Context padding**: 64px around each tile with red box marking annotation region
- **Prepare tiles**: `python scripts/prepare_annotation_tiles.py --grid 5 --target-width 1500 --detection-dir <detections> --output-dir <output>`
- **Annotate locally**: `uv run annotate_napari.py --n 20`

### Coordinate Chain
original image coords → ÷norm_scale → normalized coords → +ann_offset → context-crop (display) coords
Reverse on save. Points outside red box are auto-filtered.

## Model Training

- Architecture: ResNet34 encoder + UNet decoder, 2-ch output (heatmap + radius)
- Loss: Gaussian focal loss (CenterNet-style)
- Always use `--target-width 1500` for resolution normalization
- Empty tiles (0 annotations) are automatically skipped during training
- Training crops: 256x256 with reflect padding

## Key Results

| Round | F1 (self-eval) | F1 (unseen) | Tiles | Images | Notes |
|-------|---------------|-------------|-------|--------|-------|
| 0 | 0.824 | — | 5 | 3 | Overfit to few images |
| 2 | 0.719 | — | 16 | 8 | + resolution normalization |
| 4-only | 0.511 | **0.653** | 32 | 7 | Clean annotations |
| 4-merged | 0.534 | 0.609 | 77 | 20 | Old annotations hurt |
