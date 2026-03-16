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

## Results (2026-03-16)

| Model | Backbone | Loss | P | R | F1 | TP | FP | FN |
|-------|----------|------|-----|-----|------|------|------|------|
| **E: UNet + focal-count** | **UNet** | **focal+count+TV** | **0.715** | 0.653 | **0.683** | 1428 | 569 | 759 |
| A: UNet + focal | UNet | focal | 0.456 | **0.836** | 0.590 | 1829 | 2182 | 358 |
| D: UNet + OT | UNet | OT | 0.369 | 0.809 | 0.507 | 1769 | 3027 | 418 |
| B: DINOv3 + OT | DINOv3 | OT | 0.486 | 0.080 | 0.137 | 175 | 185 | 2012 |
| C: DINOv3 + focal | DINOv3 | focal | 0.441 | 0.046 | 0.083 | 100 | 127 | 2087 |

### Analysis

**Backbone comparison (A/D/E vs B/C):**
- UNet >> DINOv3 across all loss functions. The frozen ViT-B/16 features at 1/16
  resolution are too coarse for fine-grained scale detection (~10-20px objects vs
  16×16px patches).

**Loss comparison on UNet (A vs D vs E):**
- **Focal-count (E) is the best loss** (F1=0.683). The count+TV regularization
  nearly doubles precision (0.456 → 0.715) by suppressing spurious detections,
  at the cost of some recall (0.836 → 0.653). FP dropped from 2182 to 569.
- **Pure OT (D) is the worst UNet loss** (F1=0.507). OT optimizes density
  distribution matching, producing smooth/diffuse activations that hurt peak
  extraction. More FP than focal (3027 vs 2182).
- **Pure focal (A)** has the highest recall but over-detects heavily.

**Loss comparison on DINOv3 (B vs C):**
- OT beats focal (0.137 vs 0.083), but both are too low to be useful.

### Key insight

The focal-count loss combines the strengths of both approaches:
- Focal loss for sharp peak detection (high recall)
- Count regularization to suppress over-detection (high precision)
- TV smoothing to reduce noise between real peaks

The count term uses `L1(sum(sigmoid(pred)), sum(gt_heatmap))` — matching heatmap
mass rather than integer point count, which is self-consistent with the focal
target. Weight `lambda_count=0.001` balances the count term (~5) against focal (~30).

### Per-image breakdown (Model E)

| Image | P | R | F1 | GT | Det | Notes |
|-------|-----|-----|------|-----|-----|-------|
| 787faa253da22059 | 0.88 | 0.62 | 0.73 | 1231 | 867 | Best F1, large image |
| d6f6cb7aee9d1acd | 0.69 | 0.81 | 0.74 | 77 | 90 | Small image, good balance |
| 1f3430830baf4e5a | 0.94 | 0.54 | 0.69 | 423 | 245 | Very high precision |
| 5303f1c53455f104 | 0.47 | 0.91 | 0.62 | 409 | 795 | Over-detects on this one |
| 9d83a439928d966c | 0.00 | 0.00 | 0.00 | 47 | 0 | Zero detections — edge case |

## Notes

- DINOv3 requires `transformers>=5.3` and a HuggingFace license agreement.
- First run will download ~350MB encoder weights; subsequent runs use cache.
- The prior F1=0.653 from MEMORY.md was on a different eval split; the round-05
  evaluation gives F1=0.590 for Model A.
- Focal-count lambda_count=0.001 (via --lambda-ot flag). Higher values (0.1) cause
  the count term to dominate and degrade performance.
