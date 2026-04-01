# Concept: Semi-Supervised Turtle Head Segmentation

**Status**: nascent
**Created**: 2026-04-01
**Updated**: 2026-04-01

## Idea

Use rough automatically-generated masks (from local variance + convex hull) as pseudo-labels to train a dedicated segmentation model for sea turtle heads. The rough masks bootstrap training; optional manual correction via Label Studio refines the hardest cases. The trained model then produces clean, consistent masks across all images.

Pipeline:
1. Generate rough masks on all images using local variance + convex hull (no ML, fully automatic)
2. Optionally review and correct worst masks in Label Studio (active learning: prioritize low-confidence predictions)
3. Train a lightweight model (YOLO-Seg or small UNet) on the pseudo-labels
4. Run trained model on full dataset for final clean masks

## Motivation

The variance + convex hull method produces decent masks (~0.6-0.8 IoU with SAM) but has failure modes:
- Misses low-texture areas (smooth beak, eye region)
- Convex hull can over-extend past the actual head boundary
- Inconsistent quality across orientations (top views are harder)

A trained model can learn the concept of "turtle head shape" from thousands of rough examples and generalize better than a fixed heuristic. Semi-supervised approach means we don't need to manually annotate thousands of masks — just fix the worst ones.

## Background

### Label Studio
- Open source annotation platform, supports image segmentation (polygons, brushes, SAM-assisted)
- Can import pre-annotations (our rough masks) for review/correction
- Active learning integration: prioritize images where the model is least confident
- Self-hosted, runs locally

### YOLO-Seg (YOLOv8/v11)
- Ultralytics YOLO includes instance segmentation
- Fast training, small models (yolov8n-seg ~3.4M params)
- Can train on COCO-format annotations exported from Label Studio
- Inference is fast enough to run on full dataset in minutes
- Produces both bounding box + segmentation mask

### Alternative: Fine-tuned SAM
- SAM2 can be fine-tuned on domain-specific data
- Heavier model but potentially better boundary quality
- Already used in the current pipeline (but on raw images, not enhanced)

### UNet baseline
- Experiment 006 (lizard scales) already has a UNet + focal loss pipeline
- Could reuse that architecture for binary turtle segmentation
- Simple, well-understood, trains fast

## Open Questions

- How many manual corrections are needed to meaningfully improve mask quality?
- Is YOLO-Seg or UNet better for this task? (YOLO gives bbox + mask; UNet is mask-only)
- Should we fine-tune SAM2 instead of training from scratch?
- What's the right balance between annotation effort and mask quality improvement?
- Can we use the enhanced grayscale images as input to the segmentation model, or should it work on raw color images?
- How do we evaluate mask quality without ground truth? (Could use MagicPony convergence as proxy)

## Testable Hypotheses

1. A YOLO-Seg model trained on variance+convex hull pseudo-labels will achieve higher IoU with SAM than the raw heuristic
2. Correcting 50 worst-case masks in Label Studio and retraining will improve IoU by >5% on held-out images
3. The trained segmentation model will generalize better to top-view orientations (where variance method struggles)
4. Better masks will directly improve MagicPony shape learning (lower mask loss at convergence)

## Connections

- **Based on**: experiment 008 variance+convex hull exploration, grayscale-preprocessing-underwater-reid concept
- **Related to**: enhanced-turtle-preprocessing-pipeline, sam3-masking-animalclef
- **Could lead to**: Label Studio annotation workflow, dedicated segmentation experiment, improved MagicPony training

## Notes

- Label Studio can be installed via pip: `pip install label-studio`
- YOLO-Seg: `pip install ultralytics`, train with `yolo segment train data=turtles.yaml model=yolov8n-seg.pt`
- The rough masks serve double duty: bootstrapping segmentation training AND providing initial MagicPony masks
- Consider running Label Studio on a PACE interactive node (salloc) with port forwarding for the web UI
