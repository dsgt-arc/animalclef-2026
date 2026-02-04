# Concept: SAM3/DensePose masking for AnimalCLEF matching

**Status**: nascent
**Created**: 2026-01-27
**Updated**: 2026-02-02

## Idea

Use segmentation masks from SAM3 (or existing DensePose annotations) with both bounding-box guidance and a text prompt to suppress background content before matching. For local pipelines, filter out keypoints and descriptors that lie outside the animal mask so LightGlue (or other local matchers) sees fewer background correspondences. For global pipelines, apply mask-aware pooling or masked crops to reduce background bias in embeddings.

## Motivation

AnimalCLEF images often contain cluttered backgrounds, partial occlusions, and multiple instances. Local matching is sensitive to background keypoints, which can inflate false correspondences and hurt retrieval accuracy. Masking should sharpen both local and global representations by focusing on animal pixels, improving match quality without changing the backbone.

## Background

SAM3 is a promptable segmentation foundation model that can produce instance masks for combined text + box prompts across images and videos. DensePose annotations already exist for some AnimalCLEF images. Both sources can provide masks for excluding background regions prior to feature extraction and matching.

- `docs/references/literature/2026-01-27-sam3-segment-anything.md`

## Open Questions

- Which prompt phrases work best when paired with bboxes in AnimalCLEF: generic ("animal"), species-specific, or exemplar-based prompts?
- How does mask quality vary across datasets (WhaleSharkID vs GZGC), and how sensitive is matching to mask errors?
- Is mask application better as hard filtering (drop keypoints) or as soft weighting (downweight background keypoints)?
- What is the runtime cost of SAM3 inference, and can it be amortized or cached for evaluation runs?

## Testable Hypotheses

1. Masking background keypoints with masks from text+box prompts improves top-1 retrieval accuracy for local matchers on GZGC by >= 1 pp compared to unmasked matching.
2. Masked pooling or mask-based crops from text+box prompts improve DINOv3 global embeddings more than bbox crops alone.

## Connections

- **Based on**: `docs/references/literature/2026-01-27-sam3-segment-anything.md`
- **Related to**: `users/evan/experiments/wildfusion-baseline/global/`
- **Could lead to**: `docs/experiments/NNN-sam3-masking/proposal.md`

## Notes

- SAM3 model access is gated on Hugging Face; plan for checkpoint access and local caching.
- DensePose masks may already be available for a subset of AnimalCLEF images; use them as a lower-cost baseline.
- For local features, consider masking pre-detection (ignore non-mask pixels) or post-detection (filter keypoints by mask overlap).
- For global features, consider masked average pooling over patch tokens to avoid background dominance.

## Dataset-Specific Usage

### Whale Shark ID (SharkID)

Use SAM3 text + box prompts together to produce instance masks from COCO bboxes, then apply the masks to local and global pipelines.

- **Prompt**: `"whale shark"` (optionally add `"rhincodon typus"` for recall)
- **Guidance**: Convert COCO `[x, y, w, h]` to `[x1, y1, x2, y2]` with ~5% padding; always pair with the text prompt
- **Output**: Binary masks per individual annotation; cache per image to amortize runtime

Mask usage:
- Local: filter keypoints/descriptors outside mask before matching
- Global: masked pooling over patch tokens, or crop to mask bounds for embedding

### Giraffe & Zebra (GZGC)

GZGC typically includes cluttered backgrounds and multiple animals. Prefer species-specific prompts paired with box guidance when available.

- **Prompt**: `"giraffe"` / `"zebra"` per species
- **Guidance**: If bboxes exist, apply text + box for each instance; otherwise flag as out-of-scope for now
- **Output**: Instance masks per animal to reduce background leakage in matching

Mask usage:
- Local: hard filter keypoints by mask overlap (>= 0.5) to remove background
- Global: masked pooling to improve species and individual discrimination

## Planned Work (Undone)

- [ ] Define a default bbox padding heuristic per dataset
- [ ] Select prompt vocabulary per species and document variants
- [ ] Establish mask quality checks for text+box outputs
- [ ] Measure runtime impact of SAM3 inference with caching
- [ ] Compare text+box masking against bbox-only baselines
