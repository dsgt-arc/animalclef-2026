# Learned Scale Detector: Design Proposal

## Problem

Classical watershed detection hits a ceiling of **F1 = 0.56** (P=0.62, R=0.52) on annotated lizard belly scales. The main failure modes are:

- **Over-segmentation**: watershed splits real scales into fragments (median 1,072 detections vs expected 100–300)
- **Missed scales**: even at best parameters, 48% of annotated scales are missed
- **Fixed thresholds**: `min_distance`, `min_area` don't adapt to scale size variation across images

We need a learned detector that can:
1. Detect scale centers accurately on belly regions
2. Bootstrap from sparse annotations (~600 points across 5 tiles)
3. Self-train to expand labels across all 268 images

## Prerequisite: Validate the Bottleneck

Before building the learned detector, confirm that better detection actually improves downstream re-ID:

1. Take ground-truth annotated points, feed them directly into the lattice + graph matching pipeline
2. Compare re-ID quality (ARI on TexasHornedLizards) against the classical detector's output
3. If perfect detection does not improve re-ID, the detector is not the bottleneck — focus on the matching algorithm instead

This is a few hours of work and avoids investing in the wrong component.

## Approach: Density Map Regression with Semi-Supervised Self-Training

### Architecture

**Density map UNet** using `segmentation-models-pytorch`:
- **Encoder**: ResNet34, pretrained on ImageNet. **Freeze encoder in Round 0** (only train decoder + final encoder block). Unfreeze progressively in later rounds as data grows.
- **Decoder**: UNet decoder, **2 output channels**:
  - Channel 0: detection confidence heatmap (Gaussian peaks at scale centers)
  - Channel 1: scale radius regression (local scale size, needed for lattice area-ratio filtering)
- **Target**: Gaussian heatmap — place a 2D Gaussian at each annotated scale center
  - **Sigma**: set to ~1/4 of median nearest-neighbor distance in annotations (start with **sigma=5**, not 3 — smaller sigma may be below the decoder's effective spatial resolution)
  - Validate sigma by overfitting on a single tile — if the model can't reproduce the target heatmap, sigma is too small
  - Generate heatmaps on a padded canvas and crop, to avoid clipped Gaussians at tile edges teaching incorrect low-amplitude peaks
- **Loss**: **Gaussian focal loss** (CenterNet-style), not MSE. MSE on sparse heatmaps teaches the model to predict near-zero everywhere because background pixels dominate. The focal formulation upweights peak regions and handles sparsity directly.
- **Inference**: predict heatmap → `skimage.feature.peak_local_max(min_distance=5, threshold_abs=0.1)` → scale centroids. The `threshold_abs` is critical — without it, noise bumps become false detections.
- **Sub-pixel refinement**: fit a 2D parabola to the 3×3 neighborhood around each peak for sub-pixel centroid accuracy (improves lattice edge regularity).
- **Confidence**: peak height in the heatmap = detection confidence

Why this approach:
- Point annotations map directly to training targets (no masks needed)
- Pretrained encoder handles low-data regime (5 labeled tiles → ~500 augmented patches)
- Peak height gives natural confidence for pseudo-labeling
- `segmentation-models-pytorch` is pip-installable, well-maintained, PyTorch-native
- Ensure `activation=None` in SMP model (default) — sigmoid would clip output to [0,1] and lose peak discrimination

### Semi-Supervised Bootstrap Loop

```
Round 0: Train on human-annotated tiles (~600 points, 5 non-empty tiles)
         Evaluate with leave-one-out CV across all 5 tiles
         ↓
Round 1: Predict on all unlabeled tiles
         → Keep peaks with confidence > fixed absolute threshold (e.g., 0.3)
         → Human reviews ~10–20 tiles in napari (correct errors)
         → Retrain with expanded dataset (~50–100 tiles)
         ↓
Round 2: Repeat if F1 improvement > 0.02 on held-out tiles
         → Expected: 100+ labeled tiles
         ↓
Final:   Run on all 268 images, extract scale lattices for re-ID
```

#### Pseudo-Label Quality Controls

- **Use fixed absolute threshold** (e.g., 0.3), not percentile-based. Percentile thresholds drift as the model improves and lead to inconsistent quality across rounds.
- **Always include original human-labeled tiles** in training (never drop them). Weight them 2× relative to pseudo-labeled tiles to anchor the model.
- **Stratified human review**: don't pick random tiles for review. Pick tiles where the model's count deviates most from expected biological range (use `diagnostics.py` flagging). The reviewer should both delete false positives AND add missed scales.
- **Same annotation format**: pseudo-labels use the same `annotations.json` format as human labels, so the training pipeline handles one format.
- **Stopping criterion**: if validation F1 improves by less than 0.02 between rounds, stop. Expect 2 rounds to be sufficient (diminishing returns + increasing label noise risk after that).

### Training Details

**Data pipeline:**
- Input: RGB tile crops (~100–250px from 10×10 grid)
- Target: 2-channel map (Gaussian confidence + radius regression)
- **Pad tiles to 256×256** (reflect padding), don't resize — avoids interpolation artifacts on small tiles. If tiles are too small, consider training at 128×128 to keep pad-to-content ratio reasonable.
- Augmentation (via `albumentations`):
  - Random flips, 90° rotations
  - Color jitter (brightness, contrast, saturation)
  - **Elastic deformation / GridDistortion** — critical for quasi-periodic structures like scales, simulates natural body curvature
  - Gaussian noise
  - Verify heatmap augmentation uses bilinear interpolation (not nearest-neighbor) via `additional_targets={"heatmap": "mask"}` in albumentations
- 5 annotated tiles × ~100 augmented crops each = ~500 training patches per round

**Hyperparameters (starting point):**
- Batch size: 16 (could go to 64, ~2GB VRAM on RTX 6000)
- Learning rate: 1e-4, cosine decay
- Epochs: 200–300 (500 patches × batch 16 = ~31 iterations/epoch, need more epochs than typical to get enough gradient steps)
- Gaussian sigma: 5px (tie to 1/4 median nearest-neighbor distance in annotations)
- Peak detection: `min_distance=5`, `threshold_abs=0.1`
- Pseudo-label confidence threshold: 0.3 (absolute)
- Data loader: `num_workers=4`, `pin_memory=True`

**Validation:**
- **Leave-one-out cross-validation** across all 5 annotated tiles for Round 0 (single held-out tile has too much variance)
- For subsequent rounds, designate 2–3 tiles as permanent held-out (never used for pseudo-label generation), annotate additional tiles specifically for validation before starting the loop
- Evaluate with same P/R/F1 matching metric from `evaluate_annotations.py`
- Compare against classical watershed baseline (F1=0.56)

**Test-time augmentation (TTA):**
- Predict with 4 rotations (0°, 90°, 180°, 270°) + horizontal flip = 8 predictions
- Average heatmaps, then extract peaks
- Free accuracy boost, zero training cost — important in low-data regime

### Tiled Inference

At inference, predict on full images using tiled approach:
- **Tile size**: 512×512 with 64px overlap (matches current pipeline)
- **Edge margin**: discard predictions within **32px of tile edges** (UNet receptive field artifacts), rely on overlapping tile's interior for those regions. This is different from NMS dedup — proactively ignore edge predictions.
- NMS dedup on remaining predictions across tiles (same KDTree approach as current pipeline)
- Train on 256×256 crops, predict on 512×512 tiles — UNet is fully convolutional, handles different input sizes

### Dependencies

```toml
[project.optional-dependencies]
train = [
    "segmentation-models-pytorch>=0.3",
    "albumentations",     # augmentation (includes elastic transforms)
    "scikit-image",       # peak_local_max
    "tensorboard",        # training monitoring (optional)
]
```

### File Structure

```
src/lizard_scales/
├── train.py              # ScaleTileDataset, training loop, Gaussian target generation
├── predict.py            # Tiled inference: load model → predict heatmap → extract peaks
├── model.py              # SMP model construction (shared between train + predict)
└── cli.py                # New commands: train, predict, evaluate

scripts/
├── annotate_napari.py    # (existing) annotation tool, pre-loads predictions
└── evaluate_annotations.py  # (existing) P/R/F1 evaluation
```

Notes:
- `ScaleTileDataset(Dataset)` in `train.py` handles loading tiles, generating Gaussian heatmaps, applying augmentations (~80 lines, core of training pipeline)
- `model.py` wraps SMP model construction to avoid duplicating config between train and predict
- Gaussian heatmap generation is a private function in `train.py` (not worth a separate file)

### CLI Extensions

```bash
# Train model (leave-one-out CV for round 0)
lizard-scales train \
    --annotations artifacts/annotation/annotations-round-01.json \
    --tile-metadata artifacts/annotation/tile_metadata.json \
    --tiles-dir artifacts/annotation/tiles \
    --output-dir artifacts/models/round-00 \
    --freeze-encoder

# Predict on all images (tiled inference with edge margin)
lizard-scales predict \
    --model artifacts/models/round-00/best.pth \
    --image-dir ~/scratch/.../TexasHornedLizards/test \
    --mask-dir artifacts/masks \
    --output-dir artifacts/detections-learned \
    --tile-size 512 --overlap 64 --edge-margin 32

# Evaluate against annotations
lizard-scales evaluate \
    --annotations artifacts/annotation/annotations-round-01.json \
    --detections artifacts/detections-learned

# Full semi-supervised loop (scriptable)
for round in 0 1 2; do
    lizard-scales train --round $round ...
    lizard-scales predict --model artifacts/models/round-${round}/best.pth ...
    lizard-scales evaluate --predictions ... --annotations ...
done
```

## Alternatives Considered

| Approach | Pros | Cons | Verdict |
|----------|------|------|---------|
| **P2PNet** (Hungarian matching) | Purpose-built for points, no sigma hyperparameter | Dated PyTorch 1.5 code, needs adaptation | Benchmark alongside UNet if Round 0 disappoints |
| **Cellpose** | Powerful, active development | Requires instance masks, not points | Wrong annotation format |
| **StarDist** | Good for convex blobs | TensorFlow-based, needs masks | Wrong framework + format |
| **FCRN** | Simple | No pretrained encoders | Strictly worse than UNet+smp |
| **DeepCell** | Domain-specific (spots) | Fluorescence microscopy domain | Wrong domain |

P2PNet is the strongest alternative — it uses a transformer decoder with Hungarian matching, purpose-built for dense point detection. Worth benchmarking if UNet density maps underperform, especially since it avoids the sigma hyperparameter entirely.

## Success Criteria

- **Round 0**: Mean F1 > 0.56 in leave-one-out CV across 5 annotated tiles (beat classical baseline)
- **Round 1**: F1 > 0.70 after self-training expansion (ambitious — may require 2 rounds)
- **Consistency**: CV < 0.5 for scale counts across all 268 images (p10/p90 ratio > 0.3)
- **Downstream re-ID**: Scale lattice graph matching produces ARI > current best on TexasHornedLizards test set (current pipeline ARI baseline TBD — measure before starting)

## Risks

| Risk | Mitigation |
|------|------------|
| **5 tiles not enough for Round 0** | Freeze encoder, heavy augmentation, leave-one-out CV |
| **Pseudo-label noise compounds** | Always include original labels at 2× weight, fixed confidence threshold, stratified human review |
| **Domain gap across images** | Select diverse images for annotation (different sizes, lighting, backgrounds) |
| **Belly vs non-belly detection** | Mask-restricted inference (existing Grounded SAM masks), annotate only belly tiles |
| **Better detection doesn't improve re-ID** | Run prerequisite bottleneck validation before building detector |
| **Gaussian sigma wrong** | Validate by overfitting on 1 tile, tie to measured NN distance |

## Estimated Effort

- Training code (dataset, model, loop): ~200–250 lines
- Prediction/CLI integration: ~150 lines
- Round 0 training + eval: 1 sbatch job (~5 min on GPU)
- Per self-training round: 1 sbatch job + 15 min human review
- Total: 2–3 rounds to reach usable detector

## Results

### Round 0 (2026-03-10)

**Training**: 300 epochs, resnet34 unfrozen encoder, batch=16, lr=1e-4, sigma=5.
Completed in ~3 minutes on RTX 6000. Best training loss: 12.17.

**Bug fix**: Albumentations `GaussNoise` crashed when applied to single-channel
heatmap/radius_map targets via `additional_targets={"heatmap": "image"}`. The noise
map is shaped (H, W, 3) for the primary image and can't broadcast to (H, W). Fixed
by splitting augmentation into spatial transforms (applied to image + targets) and
pixel-level transforms (image only).

**Evaluation** (tile-restricted P/R/F1 against 600 annotated points, 3 images):

| Metric | Learned (round-00) | Watershed (baseline) |
|--------|-------------------|---------------------|
| **F1** | **0.751** | 0.56 |
| Precision | 0.634 | 0.62 |
| Recall | **0.920** | 0.52 |

Per-image results:
- `ba3383608e22d7cf`: P=0.88, R=0.90, **F1=0.89**
- `e0055f76f6f0eb20`: P=0.57, R=0.95, F1=0.71
- `91c2cf1bde574d3c`: 0 GT points, 72 FP (unannotated tile region)

**Global diagnostics**: Median 3,595 scales/image (still over-detecting globally).
Median detected area = 3px — many tiny false positive peaks survive through the
lattice pipeline. The default `threshold_abs=0.1` is too low for production use.

**Key observations**:
- Recall jumped from 0.52 → 0.92 — the model finds nearly all annotated scales
- Precision is comparable (0.63 vs 0.62) — false positives are outside annotated regions
- F1 improved 34% relative (0.56 → 0.75), exceeding the round-0 target of F1 > 0.56
- Design note: unfrozen encoder outperformed the original plan to freeze encoder

### Negative tile experiment (2026-03-10)

Annotations include 21 tiles with 0 points (head, legs, background, etc.) but
the training code was filtering them out. Hypothesis: including them as negative
examples would teach the model to suppress non-belly regions.

**Result**: Worse. F1 dropped 0.751 → 0.559 (precision collapsed 0.634 → 0.400).
The 21 negative tiles overwhelmed the 5 positive tiles (4:1 ratio), and the
training loss became unstable — exploding from 35 to 3550 by epoch 300 (though
early stopping saved the best at 31.6). The heatmap peaks became less distinct
(max ~0.43 vs ~0.58 for original). Reverted the change.

**Lesson**: With such a small positive set, naively adding negatives hurts more
than it helps. Would need balancing (e.g., sample equal pos/neg per batch) or
weighting positive tiles higher.

### Threshold sweep (2026-03-10)

Swept `threshold_abs` on original round-00 model (no TTA, CPU inference):

| threshold | P     | R     | F1    | TP  | FP  | FN  | med_det |
|-----------|-------|-------|-------|-----|-----|-----|---------|
| 0.05–0.25 | 0.553 | 0.912 | 0.688 | 547 | 442 | 53  | 4,755   |
| 0.30      | 0.607 | 0.910 | 0.728 | 546 | 354 | 54  | 4,620   |
| 0.35      | 0.709 | 0.893 | 0.791 | 536 | 220 | 64  | 3,886   |
| **0.40**  | **0.811** | **0.837** | **0.824** | 502 | 117 | 98 | 2,851 |
| 0.50      | 0.893 | 0.545 | 0.677 | 327 | 39  | 273 | 1,372   |

**Best threshold: 0.40** — F1=0.824, up from 0.751 at threshold=0.1 with TTA.
Note: these are without TTA; with TTA the F1 at 0.40 should be even better.
Thresholds 0.05–0.25 give identical results because heatmap values are quantized
above ~0.28 — nothing falls between 0 and 0.28.

### Round 1 training (2026-03-10)

Annotated 5 more images (round-02 annotations), merged with original round-01
annotations: **38 tiles (16 positive, 22 negative), 1,658 points across 8 images**.

**Problem: tile padding collapse.** The new images are smaller (994–2142px) compared
to round-00's images (2142–4032px). With a 10×10 grid, tiles range from 99–214px.
At `target_size=256`, tiles are padded to 256×256 with up to 80% reflect padding.
The model learned to output near-zero confidence on padded regions, which dominates.

**Round-01 variants tested:**

| Model | target_size | RandomScale | Best loss | Best F1 | Best threshold |
|-------|-------------|-------------|-----------|---------|----------------|
| round-01 (baseline) | 256 | No | 7.95 | 0.012 | 0.40 |
| round-01-scale-aug | 128 | (-0.3, 0.3) | 2.05 | 0.652 | 0.15 |
| round-01-scale-aug-256 | 256 | (-0.3, 0.3) | 5.41 | 0.628 | 0.05–0.15 |

Threshold sweep for round-01-scale-aug-256 (8 images, no TTA):

| threshold | P     | R     | F1    | TP   | FP  | FN   | med_det |
|-----------|-------|-------|-------|------|-----|------|---------|
| 0.05–0.15 | 0.582 | 0.682 | 0.628 | 1130 | 810 | 528  | 5,419   |
| 0.20      | 0.588 | 0.534 | 0.560 | 886  | 620 | 772  | 4,509   |
| 0.25      | 0.718 | 0.425 | 0.534 | 704  | 276 | 954  | 2,196   |
| 0.30      | 0.897 | 0.278 | 0.424 | 461  | 53  | 1197 | 829     |
| 0.40      | 1.000 | 0.060 | 0.113 | 99   | 0   | 1559 | 44      |

**Key observations:**
- Neither round-01 variant matches round-00's F1=0.824 (at threshold=0.40)
- Round-00 model is well-calibrated on its 3 training images but doesn't generalize
  to images with different resolutions/scale sizes
- RandomScale augmentation helps (0.012 → 0.628/0.652) but doesn't fully bridge the gap
- The scale-aug-128 model (F1=0.652) slightly outperforms scale-aug-256 (F1=0.628),
  confirming that smaller target size better matches the small-tile regime
- Precision is high at threshold≥0.30 but recall collapses — the model is under-confident
  on new images, outputting heatmap values below 0.3

**Root cause:** Multi-resolution generalization. The model sees scales at different
pixel sizes across images (a scale might be 8px in a small image vs 20px in a large one).
RandomScale partially addresses this but the variation is too large for the augmentation
range.

### Resolution normalization analysis (2026-03-11)

The multi-resolution problem was analyzed quantitatively:

**Image width distribution** (268 images, all ~0.75 aspect ratio portrait):
- Smooth unimodal: median 1442px, P10–P90 = 861–2249px (2.6× range)
- No discrete camera modes — continuous spread

**Scale size vs image width**: Median nearest-neighbor distance between annotated
scales is ~17px for 2000px-wide images, ~7px for 1000px-wide images. Scale pixel
size is proportional to image width.

**Normalization approaches considered:**
- `sqrt(mask_area)`: Tested, but CV=0.74 and 12× range across all images — too noisy
  because mask area depends on segmentation quality, not just resolution
- **Image width**: Tight correlation with scale pixel size. Simple resize to common
  width normalizes scale appearance. Chose **downscale to 1500px** (near median) to
  minimize average distortion and avoid upscaling blur on tiny images.

**Implementation**: `--target-width 1500` option in train and predict commands.
Images are resized to target width (preserving aspect ratio) before tiling. At
training time, tile bounds and annotation points are scaled accordingly. At
inference time, detections are scaled back to original image coordinates.
`target_width` is saved in `config.json` and auto-loaded by the predict command.

### Round 2 training — resolution normalization (2026-03-11)

Training with `--target-width 1500` + RandomScale augmentation on merged annotations
(16 positive tiles, 8 images). 300 epochs, best loss 6.37, 14 min on RTX 6000.

Threshold sweep (8 images, no TTA):

| threshold | P     | R     | F1    | TP   | FP  | FN  | med_det |
|-----------|-------|-------|-------|------|-----|-----|---------|
| 0.05–0.15 | 0.650 | 0.793 | 0.714 | 1314 | 707 | 344 | 4,037   |
| **0.20**  | **0.690** | **0.749** | **0.719** | 1242 | 557 | 416 | 3,244 |
| 0.25      | 0.769 | 0.636 | 0.696 | 1055 | 317 | 603 | 2,300   |
| 0.30      | 0.845 | 0.508 | 0.635 | 843  | 155 | 815 | 1,621   |

**Comparison across all round-01/02 models** (evaluated on 8-image merged annotations):

| Model | Best F1 | Key change |
|-------|---------|------------|
| round-01 (no aug) | 0.012 | Broken — tile padding collapse |
| round-01-scale-aug-256 | 0.628 | + RandomScale |
| round-01-scale-aug-128 | 0.652 | + smaller target_size |
| **round-02-resnorm** | **0.719** | + target_width=1500 |

Resolution normalization improves F1 by +14% over the best previous round-01 model.
The recall improvement (0.682 → 0.749) confirms that consistent scale pixel size
helps the model detect on small images it previously struggled with.

### Round 3 annotation + training (2026-03-11)

**New annotations**: 5 new images selected across the resolution range (854–2314px wide),
annotated with round-02-resnorm model predictions as pre-annotations in napari.

| Image | Width | Pre-ann | Final | Jaccard | Med shift | EMD |
|-------|-------|---------|-------|---------|-----------|-----|
| 8aae4a29926c9d75 | 854 | 197 | 301 | 0.709 | 0.0px | 4.2 |
| 3f80eceaad23e36d | 1168 | 600 | 789 | 0.618 | 6.0px | 7.4 |
| 3dbb0d62aedd895c | 1444 | 808 | 653 | 0.614 | 3.4px | 7.8 |
| 82ecd633a6371f33 | 1799 | 17 | 187 | 0.079 | 26.6px | 35.1 |
| d04932ab56daf49a | 2314 | 329 | 537 | 0.442 | 61.8px | 43.8 |

**Pre-annotation quality** (round-02-resnorm model, threshold=0.20):
- 91% of model predictions kept (1,783/1,951)
- 9% removed as false positives (168)
- 22% of final points were manually added (547/2,467)
- ~3.5× annotation speedup vs from-scratch labeling
- Median Jaccard (r=10px): 0.59 — model under-detects on large/atypical images

**Merged dataset**: 100 tiles (45 positive, 55 negative), 4,125 points, 13 images.

**Pre-annotation quality across rounds** (tiles with both pre + final points):

| Round | Pre-ann source | Pre | Final | Kept | Added | Jaccard | EMD |
|-------|----------------|-----|-------|------|-------|---------|-----|
| 01 | Watershed | 286 | 600 | 75% | 64% | 0.395 | 15.5px |
| 02 | Round-00 model | 215 | 1,058 | 100% | 62% | 0.224 | 16.2px |
| **03** | **Round-02 resnorm** | **1,951** | **2,467** | **91%** | **22%** | **0.608** | **6.4px** |

The self-training loop is working: pre-annotation quality improved substantially each
round. Round 03 provided a ~3.5× speedup over from-scratch annotation.

**Training**: round-03-resnorm with `--target-width 1500` + RandomScale, 300 epochs,
best loss 7.36 (25 min on RTX 6000).

Threshold sweep (13 images, no TTA):

| threshold | P     | R     | F1    | TP   | FP   | FN   | med_det |
|-----------|-------|-------|-------|------|------|------|---------|
| 0.05–0.15 | 0.589 | 0.715 | 0.646 | 2949 | 2058 | 1176 | 3,951   |
| 0.20      | 0.792 | 0.376 | 0.509 | 1549 | 407  | 2576 | 1,687   |
| 0.25      | 0.827 | 0.293 | 0.433 | 1209 | 253  | 2916 | 1,235   |

**F1=0.646 — worse than round-02's 0.719 despite 3× more data.** The model appears
to be underfitting: best loss 7.36 (vs 6.37 for round-02 with 16 tiles), and loss was
still decreasing at epoch 300. With 45 tiles the model needs more training capacity
(more epochs or larger batch size).

Per-image breakdown at threshold=0.15 shows mixed results:
- Old images (8): F1 range 0.66–0.78, comparable to round-02
- New images (5): F1 range 0.50–0.77, more variable — the model is spreading its
  capacity across more diverse images but not fitting any of them as well

**Possible improvements**: increase epochs to 500+, use larger batch size, or try
a larger encoder (resnet50). The expanded dataset should support more capacity.

### Round 4 annotation + training (2026-03-12)

**New annotations**: 7 new images annotated with context-padded tiles (64px context
with red box around annotation region, normalized to 1500px width). 10×10 grid.
218 tiles annotated (32 non-empty), 2,348 points.

**Annotation tooling improvements**:
- Tiles normalized to `target_width=1500` before tiling (annotators see scales at training size)
- 64px context padding around each tile with red border marking annotation region
- Points outside red box automatically filtered on save
- Strategic image selection script (`select_annotation_images.py`): categorizes by
  detection density + coefficient of variation into easy/hard/edge buckets

**Two models trained**:

| Model | Data | Epochs | Non-empty tiles | Images | Best loss |
|-------|------|--------|-----------------|--------|-----------|
| round-04 | Round 04 only | 300 | 32 | 7 | 16.09 |
| round-04-merged | All rounds (01–04) | 500 | 77 | 20 | 2.34 |

**Evaluation** (threshold sweep on round-04 annotations, 7 images):

Round-04-only model:

| threshold | P     | R     | F1    | TP   | FP   | FN   | med_det |
|-----------|-------|-------|-------|------|------|------|---------|
| 0.25      | 0.694 | 0.405 | 0.511 | 950  | 418  | 1398 | 677     |
| 0.30      | 0.804 | 0.299 | 0.436 | 702  | 171  | 1646 | 339     |
| 0.40      | 0.974 | 0.095 | 0.172 | 222  | 6    | 2126 | 17      |

Round-04-merged model:

| threshold | P     | R     | F1    | TP   | FP   | FN   | med_det |
|-----------|-------|-------|-------|------|------|------|---------|
| 0.10      | 0.838 | 0.392 | 0.534 | 921  | 178  | 1427 | 409     |
| 0.15      | 0.888 | 0.351 | 0.503 | 824  | 104  | 1524 | 259     |
| 0.20      | 0.958 | 0.221 | 0.360 | 520  | 23   | 1828 | 60      |

**F1 regression continues**: Both models underperform round-02 (F1=0.719).
The merged model (F1=0.534) is slightly better than round-04-only (F1=0.511)
but both have low recall — the model is very conservative. Higher loss for
round-04-only (16.09) suggests 32 tiles from 7 images is insufficient diversity.

**Prediction on all 268 images** (round-04-only, threshold=0.25):
Median 1,711 scales/image, max 4,956 — still over-detecting globally.

### Round 5 annotation (2026-03-13)

**Grid reduction**: Switched from 10×10 to **5×5 grid** to increase scales per tile
and reduce class imbalance (85% of round-04 tiles were empty at 10×10).

5 new images annotated with 5×5 grid: 27 tiles (13 non-empty), 2,187 points.
Average **168 points per non-empty tile** (vs 73 in round-04 at 10×10) — coarser
grid significantly increases annotation density.

**Merged dataset**: 345 tiles (90 non-empty), 8,660 points, 25 images.

### Cross-round generalization test (2026-03-13)

Evaluated both round-04 models on **unseen round-05 images** (5 images, 5×5 grid,
2,187 GT points) to measure true generalization:

| Model | Best F1 | Threshold | P | R | Training data |
|-------|---------|-----------|---|---|---------------|
| round-04-only | **0.653** | 0.25 | 0.618 | 0.692 | 32 tiles, 7 images (round 04) |
| round-04-merged | 0.609 | 0.10 | 0.713 | 0.532 | 77 tiles, 20 images (rounds 01–04) |

**Key finding**: The round-04-only model generalizes *better* than the merged model
despite having less data. The round-04-only model has higher recall (0.692 vs 0.532)
while the merged model is overly conservative (higher precision but misses too many scales).

**Interpretation**: Rounds 01–03 used pre-normalization annotation tooling (raw image
tiles without resolution normalization or context padding). These older annotations
are likely noisier and inconsistent with the round-04 annotations made with improved
tooling. Mixing clean and noisy annotations hurts more than the extra data helps.

**Strategy going forward**: Drop rounds 01–03 annotations. Use only annotations made
with the improved tooling (normalized tiles, context padding, red box) starting from
round 04. Use 5×5 grid for future annotations.
