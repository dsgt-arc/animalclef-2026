# Concept: Semi-Supervised Turtle Head Segmentation

**Status**: developing
**Created**: 2026-04-01
**Updated**: 2026-04-01 (v2: SAM fine-tuning as primary approach, noisy label training)

## Idea

Fine-tune SAM2's mask decoder on rough heuristic masks (local variance + convex
hull) using noisy label training. SAM already has excellent edge detection from
pretraining — it just doesn't know which edges define "turtle head." The rough
masks tell it the approximate region; SAM's edge priors snap the boundary to the
real head outline.

Pipeline:
1. Generate rough masks on all enhanced grayscale images using local variance +
   convex hull (fully automatic, no ML)
2. Binary QA pass: flag each mask as "good enough" or "bad" (no redrawing —
   just yes/no per image, ~1000 images in 30 minutes)
3. Fine-tune SAM2 decoder on the "good enough" subset (freeze image encoder,
   train mask decoder with noisy label loss)
4. Run fine-tuned SAM on all images (including the "bad" ones) for final masks

The key insight: we don't need pixel-perfect training labels. SAM's pretrained
edge knowledge does the boundary refinement — the rough masks just need to be
in the right ballpark to teach SAM "this region is the turtle head."

## Motivation

The variance + convex hull method produces decent masks but has failure modes:
- Misses low-texture areas (smooth beak, eye region)
- Convex hull can over-extend past the actual head boundary
- Inconsistent quality across orientations (top views are harder)

Raw SAM (without fine-tuning) also has issues on turtle images:
- Sometimes segments water reflections or algae patches as separate objects
- Over-segments when given a center-point prompt
- Doesn't know turtle-specific anatomy (beak, temporal region)

Fine-tuned SAM combines the best of both:
- Rough masks provide the "what" (this blob is the turtle)
- SAM's pretrained edges provide the "where exactly" (snap to real boundaries)
- Noisy label training handles imperfect pseudo-labels gracefully

## Background

### Why SAM fine-tuning over training from scratch

SAM's image encoder (ViT-H/L) learned universal edge and region features from
1B+ masks. Fine-tuning only the lightweight mask decoder (~4M params) preserves
this boundary knowledge while adapting the "what to segment" decision. Training
a UNet or YOLO-Seg from scratch would need to relearn edge detection from our
small dataset (~6,000 masks).

### Noisy label training

Standard approach for learning from imperfect labels:
- The model learns the underlying pattern (turtle head shape) while being
  robust to per-sample label noise (heuristic mask errors)
- SAM's strong pretrained prior acts as a regularizer — it won't learn to
  reproduce heuristic artifacts (jagged convex hull edges) because its edge
  features pull predictions toward real boundaries
- Loss weighting: can downweight pixels near the mask boundary where the
  heuristic is least reliable

### SAM2 fine-tuning approaches

| Approach | What's trained | Params | Training time | Boundary quality |
|----------|---------------|--------|---------------|-----------------|
| Full decoder | Mask decoder + prompt encoder | ~4M | ~1 hour | Best |
| LoRA adapter | Low-rank adapters on decoder | ~100K | ~20 min | Good |
| Prompt tuning | Learned prompt embeddings only | ~10K | ~10 min | Moderate |

Recommendation: Start with full decoder fine-tuning (still fast, best quality).
Fall back to LoRA if overfitting is an issue.

### Binary QA workflow

Instead of pixel-level correction in Label Studio, use a simple binary review:
- Display each image with its rough mask overlay
- Reviewer clicks "good" or "bad" (keyboard shortcut, one keystroke per image)
- "Good" masks go to training set, "bad" masks are excluded
- This can be done in a simple Python script with matplotlib, or Label Studio
  with a binary classification interface

This is much faster than redrawing masks (~2 seconds per image vs ~30 seconds)
and sufficient for noisy label training — we just need to exclude the worst
failures, not fix them.

### Label Studio (for optional detailed correction)

- Open source annotation platform, supports image segmentation
- Can import pre-annotations (rough masks) for review/correction
- SAM-assisted mode: click to refine boundaries using SAM's own predictions
- Self-hosted, runs locally or on PACE via port forwarding

## Open Questions

- What fraction of variance+convex hull masks are "good enough" for training?
  (If >80%, the QA pass is quick)
- How many training masks does SAM decoder need to learn "turtle head"?
  (Probably <1000 given the strong pretrained features)
- Does fine-tuning on enhanced grayscale images generalize to raw color input?
  (Or should we always enhance first at inference time too?)
- What noisy label loss works best? (Standard cross-entropy may be fine given
  SAM's regularizing prior, or use soft labels near mask boundaries)
- Should we use center-point prompts during fine-tuning (matching inference),
  or mask prompts (feeding the rough mask as a prompt)?
- How do we evaluate without ground truth? Options: visual inspection,
  MagicPony convergence as proxy, or annotate a small test set (~50 images)

## Testable Hypotheses

1. **SAM fine-tuned on rough masks outperforms both raw SAM and the heuristic**:
   Higher IoU with manually annotated test set (need ~50 ground truth masks).

2. **Binary QA is sufficient** — excluding "bad" masks without correction
   produces a model that handles those failure cases anyway (SAM's edge prior
   generalizes past the training distribution).

3. **Fine-tuned SAM produces masks that improve MagicPony training**: Lower
   mask loss at convergence compared to variance+convex hull masks or raw SAM
   masks.

4. **The approach is fast end-to-end**: <2 hours total (mask generation +
   QA review + SAM fine-tuning + inference on full dataset).

## Connections

- **Based on**: experiment 008 variance+convex hull exploration,
  [grayscale-preprocessing-underwater-reid](grayscale-preprocessing-underwater-reid.md),
  [enhanced-turtle-preprocessing-pipeline](enhanced-turtle-preprocessing-pipeline.md)
- **Related to**: [sam3-masking-animalclef](sam3-masking-animalclef.md),
  [canonical-representations-for-animal-reid](canonical-representations-for-animal-reid.md)
- **Could lead to**: Improved MagicPony v6 training, reusable turtle
  segmentation model for the competition pipeline

## Notes

- SAM2: `pip install segment-anything-2` or from Meta's repo
- Fine-tuning example: Meta provides `train.py` for decoder fine-tuning
- The rough masks are generated on enhanced grayscale images — fine-tuning
  should also use enhanced images as input for consistency
- For QA: a simple matplotlib-based reviewer script (spacebar=good, x=bad,
  arrow keys to navigate) would be faster than Label Studio for binary review
- MagicPony needs binary masks at 256x256 — SAM output at any resolution can
  be resized
