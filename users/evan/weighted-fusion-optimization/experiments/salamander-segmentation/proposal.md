# Proposal: YOLO26 Salamander Segmentation

**Status**: in-progress
**Created**: 2026-03-10
**Author**: codex

## Hypothesis

A YOLO26 segmentation model fine-tuned on the provided salamander polygon labels will produce accurate salamander masks on the held-out validation set and transfer well enough to AnimalCLEF 2026 `SalamanderID2025` images for qualitative preprocessing QA.

## Background

Salamander preprocessing is already an active track in this workspace, but the current repo state does not contain a self-contained experiment directory for directly training and checking a YOLO26 salamander segmenter from a local labeled export. The user-provided Roboflow zip gives an immediate supervised segmentation path that can be validated quantitatively and then inspected qualitatively on the full AnimalCLEF salamander dataset.

## Method

### Approach

Normalize the provided Roboflow YOLO26 export into a clean single-class segmentation dataset, train a YOLO26 segmentation model starting from a local pretrained checkpoint, validate it on the held-out Roboflow `valid` split, and then run the trained checkpoint on AnimalCLEF `SalamanderID2025` images to inspect saved overlay predictions.

### Setup

| Component | Details |
|-----------|---------|
| Data | `experiments/salamander-segmentation/My First Project.v1i.yolo26.zip` normalized into a single-class YOLO segmentation dataset; AnimalCLEF 2026 local root `~/scratch/animalclef2026` for transfer inference |
| Compute | 1 GPU, 4-8 CPUs, 32G RAM; default SLURM jobs in this directory |
| Dependencies | `ultralytics`, `pandas`, `pyyaml`, `pillow` |
| Code | `experiments/salamander-segmentation/{prepare_dataset.py,train_yolo26.py,predict_animalclef.py}` |

### Procedure

1. Extract and normalize the Roboflow export into `data/yolo26_single_class/`.
2. Train `yolo26s-seg.pt` on the normalized `train` split and validate on the normalized `val` split.
3. Record the best checkpoint and the validation mask metrics.
4. Predict masks for AnimalCLEF `SalamanderID2025` images, save overlays, and generate a QA grid for manual inspection.
5. Summarize validation performance and qualitative transfer behavior in `results.md`.

### Variables

- **Independent**: base checkpoint, epochs, batch size, confidence/IoU thresholds at inference
- **Dependent**: validation mask mAP, precision/recall, transfer mask coverage, qualitative overlay quality
- **Controlled**: training dataset, image size, single-class label mapping, output directory structure

## Evaluation

### Metrics

| Metric | Description |
|--------|-------------|
| mask mAP50 | Segmentation overlap quality at IoU 0.50 on the validation split |
| mask mAP50-95 | Primary segmentation quality metric across IoU thresholds |
| mask precision / recall | False-positive and false-negative tradeoff on validation images |
| prediction coverage | Fraction of AnimalCLEF images with at least one predicted salamander mask |

### Baseline

Initial baseline is the pretrained `yolo26s-seg.pt` checkpoint before salamander-specific fine-tuning. The experiment will compare the fine-tuned checkpoint's validation metrics against that starting point if a baseline validation run is added.

### Success Criteria

- **Confirm if**: validation mask `mAP50-95` is high enough to support downstream salamander masking and AnimalCLEF QA overlays show mostly correct body masks on typical images
- **Reject if**: validation metrics are weak or AnimalCLEF overlays systematically miss bodies, over-segment the background, or collapse on common viewpoints

## Limitations

- The Roboflow export is small (`874` total labeled images) and may not cover full AnimalCLEF salamander variation.
- The provided labels required normalization from a two-class export into a single salamander class.
- AnimalCLEF transfer inspection is qualitative unless a second labeled evaluation set is created.

