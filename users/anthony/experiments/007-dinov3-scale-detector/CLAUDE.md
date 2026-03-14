# Experiment 007: DINOv3 + OT Loss Scale Detector

## Working Directory

Always `cd` to this experiment root before running commands:
```
/storage/project/ps-dsgt_clef2026-0/amiyaguchi3/animalclef-2026/users/anthony/experiments/007-dinov3-scale-detector
```

## Quick Reference

### CLI
```bash
dinov3-scales train     # DINOv3 training (GPU)
dinov3-scales predict   # tiled inference with TTA (GPU)
# Eval/diagnose/visualize: use lizard-scales CLI (shared via path dep)
lizard-scales evaluate  # P/R/F1 against annotations
lizard-scales diagnose  # summary stats
lizard-scales visualize # overlay PNGs
```

### SLURM Jobs
```bash
sbatch jobs/run-train.sbatch \
  --annotations artifacts/annotation-round-04/annotations.json \
  --tile-metadata artifacts/annotation-round-04/tile_metadata.json \
  --output-dir artifacts/models/dinov3-ot-r04 \
  --target-width 1500 --epochs 500
```

### Image Data
- Test images: `~/scratch/animalclef-2026/data/animal-clef-2026/images/TexasHornedLizards/test/`
- Masks: `artifacts/masks/` (symlink to 006)
- Annotations: `artifacts/annotation/` (symlink to 006)

## Architecture

- **Encoder**: DINOv3 ViT-B/16 (`facebook/dinov3-vitb16-pretrain-lvd1689m`), fully frozen
- **Decoder**: 4× ConvUpsampleBlock (768→256→128→64→32) + 1×1 head → 2 channels
- **Output**: density heatmap (channel 0) + radius map (channel 1)
- **Patch tokens**: Skip CLS + 4 register tokens, reshape to spatial grid at 1/16 resolution
- **Input constraint**: H and W must be divisible by 16 (auto-padded in predict)

## Loss Functions

### OT loss (default, `--loss-type ot`)
DM-Count-style three-term loss:
1. **Count loss**: L1 between density sum and GT point count
2. **OT loss**: Sinkhorn divergence between density distribution and GT points (downsampled to 64×64)
3. **TV loss**: Total variation regularization on density map
- Plus radius regression (smooth L1 at peak locations, weight 0.1)
- Weights: `loss = count + 0.1 * ot + 0.01 * tv + 0.1 * radius`

### Focal loss (comparison, `--loss-type focal`)
Same as 006's Gaussian focal loss (CenterNet-style) for direct architecture comparison.

## Key Differences from 006

| | 006 (UNet) | 007 (DINOv3) |
|---|---|---|
| Encoder | ResNet34 (trainable) | DINOv3 ViT-B/16 (frozen) |
| Decoder | smp.Unet | 4× bilinear upsample + conv |
| Loss | Gaussian focal | OT counting (or focal) |
| Checkpoints | Full model (~50MB) | Decoder only (~10MB) |
| Input constraint | Any size | Divisible by 16 |
| Deps | segmentation-models-pytorch | transformers, geomloss |

## Training Notes

- Always use `--target-width 1500` for resolution normalization
- `target_size` is auto-rounded to nearest multiple of 16
- Encoder stays in eval mode (frozen BN stats) while decoder trains
- Point coordinates tracked through augmentations via albumentations keypoints (for OT loss)
- With ~30 tiles, training takes ~5-10 minutes on RTX 6000
