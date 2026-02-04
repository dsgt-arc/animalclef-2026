# Reference: SAM 3 (Segment Anything with Concepts)

**Source**:
- https://ai.meta.com/sam3/
- https://github.com/facebookresearch/sam3
- https://huggingface.co/facebook/sam3
- https://arxiv.org/abs/2511.16719
**Date Captured**: 2026-01-27
**Type**: paper

## Summary

SAM 3 is a unified foundation model for promptable segmentation that detects, segments, and tracks objects in images and videos using concept prompts (short noun phrases and/or visual exemplars). The paper and repo describe a detector + tracker architecture with a presence head, trained using a large open-vocabulary dataset with millions of concepts. The public codebase and Hugging Face model card show how to run inference with text/box/point prompts and produce instance masks, boxes, and scores, which can be repurposed for AnimalCLEF background suppression and mask-based matching.

## Key Points

- SAM 3 introduces Promptable Concept Segmentation (PCS): prompts are text phrases and/or visual exemplars, returning masks and identities for all matching objects in the image or video.
- Architecture couples a DETR-style detector and a memory-based tracker that share a backbone; a presence head improves discrimination across similar prompts.
- Training uses a large-scale SA-Co dataset (millions of concept labels) and improves on prior SAM-style interactive segmentation.
- The open-source repo provides image + video predictors, and Hugging Face offers Transformers APIs (Sam3Model/Sam3Processor) with mask-generation pipelines.
- Access to checkpoints on Hugging Face is gated (requires agreeing to share contact information) and the repo targets Python 3.12 + PyTorch 2.7 + CUDA 12.6.
- **AnimalCLEF usage**: use SAM3 (or SAM/DensePose) masks to remove background keypoints before matching, improving local feature quality in cluttered scenes.

## Relevant Sections

### Model overview (arXiv + repo)

- PCS formulation: prompts specify concepts and produce instance masks plus identities; supports images and videos.
- Detector + tracker share a vision backbone; presence head decouples recognition from localization.
- SA-Co dataset created at scale with millions of concept labels to train open-vocabulary segmentation.

### Inference interfaces (repo + Hugging Face)

- GitHub repo shows image and video predictors (`build_sam3_image_model`, `build_sam3_video_predictor`) and text/box/point prompts.
- Hugging Face Transformers exposes `Sam3Model` and `Sam3Processor`, plus a mask-generation pipeline for automatic masks.
- Outputs include masks, bounding boxes, and scores; semantic segmentation outputs are also provided via the HF API.

### Potential AnimalCLEF usage

- **Segmentation Masking**: use SAM3 masks (or existing DensePose masks) to filter out background keypoints before matching.
- Use masks to crop global embeddings (mask-aware pooling) or to constrain local matchers to animal regions.
- Text prompts like "animal" or species names can provide open-vocabulary instance masks when bounding boxes are missing.

## Connections

- **Related concepts**: `docs/concepts/finetuning-dinov3.md`
- **Informs experiments**: `users/evan/experiments/wildfusion-baseline/global/`

## Raw Notes

- Paper: https://arxiv.org/abs/2511.16719
- Repo: https://github.com/facebookresearch/sam3
- HF model card and Transformers usage: https://huggingface.co/facebook/sam3
- Meta project page: https://ai.meta.com/sam3/
