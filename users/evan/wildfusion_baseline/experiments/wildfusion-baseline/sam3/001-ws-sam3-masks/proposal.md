# Proposal: SAM3 Mask Precompute (WhaleSharkID, Auto Prompt)

**Status**: proposed
**Created**: 2026-02-03
**Author**: evan

## Hypothesis

Auto prompt SAM3 masks on bbox crops will produce usable foreground masks for WhaleSharkID that can be reused by SAM3-masked baselines without manual prompt tuning.

## Background

SAM3 mask precompute is required before running WildFusion pipelines with `--mask-source sam3`. WhaleSharkID provides bounding boxes, so this run will generate bbox-cropped SAM3 masks with the default auto prompt. The resulting masks are shared across both `mask` and `mask-crop` modes (no separate cache per mode).

## Method

### Approach

Run `wildfusion_baseline sam3-masks` on WhaleSharkID with bbox cropping and the auto prompt setting.

### Setup

| Component | Details |
|-----------|---------|
| Data | WhaleSharkID (alias: whaleshark), bbox enabled |
| Compute | 1 GPU, 30 CPU cores, 64 GB RAM |
| Dependencies | wildfusion_baseline + sam3 extra, transformers with Sam3Model |
| Code | `users/evan/wildfusion_baseline` (CLI: `python -m wildfusion_baseline sam3-masks ...`) |

### Procedure

1. Sync dependencies with `uv sync --extra sam3`.
2. Run `train.sbatch` to precompute masks.
3. Confirm outputs under `processed/whalesharkid/masks/sam3/auto/bbox/` for downstream `mask` and `mask-crop` evaluations.

### Variables

- **Independent**: prompt setting (auto), bbox flag (enabled)
- **Dependent**: masks saved, empty mask count, runtime
- **Controlled**: dataset, thresholds, batch size, device

## Evaluation

### Metrics

| Metric | Description |
|--------|-------------|
| Masks saved | Number of mask PNGs written |
| Empty masks replaced | Count of images with no SAM3 mask |
| Runtime | Wall time to complete precompute |

### Success Criteria

- Masks generated for all images with bbox crops.
- Empty mask replacements are reported and within an acceptable range.

## Limitations

- Single dataset and prompt setting.
- Mask quality not yet scored against human annotations.
