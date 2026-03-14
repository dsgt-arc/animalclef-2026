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

## Results

| Model | P | R | F1 | Notes |
|-------|---|---|----|----|
| A: UNet + focal | — | — | 0.653* | *From MEMORY.md, round-04-only on unseen |
| B: DINOv3 + OT | — | — | — | |
| C: DINOv3 + focal | — | — | — | |

## Expected Outcomes

- **DINOv3 backbone** should provide better features for distinguishing scales from
  background texture, since ViT self-attention captures long-range spatial patterns
  that CNNs miss at the tile level.
- **OT loss** should improve spatial precision by directly optimizing point-to-density
  alignment instead of relying on Gaussian heatmap rendering (which bakes in the sigma
  hyperparameter).
- If Model C (DINOv3 + focal) already beats Model A, the backbone is the main driver.
  If Model B beats C but C doesn't beat A, the OT loss is compensating for a weaker
  feature representation — which would be surprising.

## Notes

- The round-04 UNet F1=0.653 number is on "unseen images" which may or may not be
  exactly the round-05 images. Need to verify by re-running prediction + evaluation.
- DINOv3 requires `transformers>=5.3` and a HuggingFace license agreement.
- First run will download ~350MB encoder weights; subsequent runs use cache.
