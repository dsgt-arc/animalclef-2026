# Architecture Comparison: UNet vs DINOv3 for Scale Detection

## Objective

Compare the DINOv3 frozen backbone + OT loss against the existing UNet + focal loss
baseline from experiment 006. Isolate whether gains come from the backbone (DINOv3 vs
ResNet34) or the loss function (OT vs focal).

## Experimental Design

**Train set**: Round 04 annotations (32 tiles, 7 images, 2348 points, 10×10 grid)
**Eval set**: Round 05 annotations (27 tiles, 5 images, 2187 points, 5×5 grid)

The round 05 images are completely disjoint from round 04, so this is a true
held-out generalization test.

### Models

| ID | Backbone | Loss | Train data | Purpose |
|----|----------|------|------------|---------|
| A | ResNet34 UNet (006) | Gaussian focal | Round 04 | Existing baseline |
| B | DINOv3 ViT-B/16 (007) | OT counting | Round 04 | Full new approach |
| C | DINOv3 ViT-B/16 (007) | Gaussian focal | Round 04 | Isolate backbone effect |

- **A vs C**: Same loss, different backbone → measures DINOv3 feature quality
- **B vs C**: Same backbone, different loss → measures OT loss benefit
- **A vs B**: Full comparison of old vs new approach

### Shared Settings

All models use:
- `--target-width 1500` (resolution normalization)
- `--epochs 500`
- `--lr 1e-4`
- `--sigma 5.0`
- `--batch-size 16`
- Evaluation: `lizard-scales evaluate --match-radius 20`

## Commands

### Model A: UNet baseline (already trained)

Existing checkpoint: `006-horned-lizard-scales/artifacts/models/round-04/best.pth`

```bash
# Predict on round-05 images (from 006 directory)
cd ../006-horned-lizard-scales
uv run lizard-scales predict \
  --model artifacts/models/round-04/best.pth \
  --mask-dir artifacts/masks \
  --output-dir artifacts/detections-r04-on-r05 \
  --device cuda

# Evaluate against round-05 annotations
uv run lizard-scales evaluate \
  --annotations artifacts/annotation-round-05/annotations.json \
  --tile-metadata artifacts/annotation-round-05/tile_metadata.json \
  --detections artifacts/detections-r04-on-r05
```

### Model B: DINOv3 + OT loss

```bash
cd ../007-dinov3-scale-detector

# Train
sbatch jobs/run-train.sbatch \
  --annotations artifacts/annotation-round-04/annotations.json \
  --tile-metadata artifacts/annotation-round-04/tile_metadata.json \
  --output-dir artifacts/models/dinov3-ot-r04 \
  --target-width 1500 --epochs 500 --loss-type ot

# Predict
uv run dinov3-scales predict \
  --model artifacts/models/dinov3-ot-r04/best.pth \
  --mask-dir artifacts/masks \
  --output-dir artifacts/detections-dinov3-ot-r04 \
  --device cuda

# Evaluate
uv run lizard-scales evaluate \
  --annotations artifacts/annotation-round-05/annotations.json \
  --tile-metadata artifacts/annotation-round-05/tile_metadata.json \
  --detections artifacts/detections-dinov3-ot-r04
```

### Model C: DINOv3 + focal loss

```bash
# Train
sbatch jobs/run-train.sbatch \
  --annotations artifacts/annotation-round-04/annotations.json \
  --tile-metadata artifacts/annotation-round-04/tile_metadata.json \
  --output-dir artifacts/models/dinov3-focal-r04 \
  --target-width 1500 --epochs 500 --loss-type focal

# Predict
uv run dinov3-scales predict \
  --model artifacts/models/dinov3-focal-r04/best.pth \
  --mask-dir artifacts/masks \
  --output-dir artifacts/detections-dinov3-focal-r04 \
  --device cuda

# Evaluate
uv run lizard-scales evaluate \
  --annotations artifacts/annotation-round-05/annotations.json \
  --tile-metadata artifacts/annotation-round-05/tile_metadata.json \
  --detections artifacts/detections-dinov3-focal-r04
```

## Results (2026-03-15)

| Model | P | R | F1 | TP | FP | FN |
|-------|-----|-----|------|------|------|------|
| A: UNet + focal | 0.456 | **0.836** | **0.590** | 1829 | 2182 | 358 |
| B: DINOv3 + OT | 0.486 | 0.080 | 0.137 | 175 | 185 | 2012 |
| C: DINOv3 + focal | 0.441 | 0.046 | 0.083 | 100 | 127 | 2087 |

### Analysis

- **UNet baseline (A) wins decisively.** F1=0.590 vs 0.137 and 0.083.
- **Both DINOv3 models have very low recall** (~5-8%). They detect very few scales.
- **A vs C** (same focal loss, different backbone): UNet >> DINOv3. The frozen ViT-B/16
  features at 1/16 resolution are too coarse for fine-grained scale detection. Scales
  are small (~10-20px) relative to ViT patches (16×16px), so individual scales fall
  within or between patches and lack spatial resolution for precise localization.
- **B vs C** (same backbone, different loss): OT beats focal on DINOv3 (0.137 vs 0.083),
  suggesting OT loss helps, but not enough to overcome the weak backbone features.
- **Conclusion**: For small-object point detection at this scale, a trainable CNN with
  skip connections (UNet) significantly outperforms a frozen ViT backbone. The ViT's
  coarse patch tokenization loses the spatial detail needed for precise localization.

### Possible improvements (not pursued)

- Fine-tune the DINOv3 encoder (unfreeze some layers) to adapt features to this domain
- Use DINOv2/v3 at higher resolution or with smaller patch size (ViT-S/8)
- Use DINOv3 features as auxiliary input to the UNet rather than replacing it

## Notes

- DINOv3 requires `transformers>=5.3` and a HuggingFace license agreement.
- First run will download ~350MB encoder weights; subsequent runs use cache.
- The prior F1=0.653 from MEMORY.md was on a different eval split; the round-05
  evaluation gives F1=0.590 for Model A.
