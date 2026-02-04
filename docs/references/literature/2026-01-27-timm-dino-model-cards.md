# Reference: timm DINOv2/DINOv3 model cards (token outputs)

**Source**:
- https://huggingface.co/timm/vit_base_patch14_reg4_dinov2.lvd142m
- https://huggingface.co/timm/vit_base_patch16_dinov3.lvd1689m
**Date Captured**: 2026-01-27
**Type**: documentation

## Summary

The timm model cards for DINOv2 reg4 and DINOv3 ViT backbones show how to extract unpooled token sequences via `forward_features`, then pool with `forward_head` or `num_classes=0`. They also document the expected input sizes and provide concrete token-sequence shapes that imply the token breakdown (CLS + registers + patches), which is useful for explicit token pooling choices.

## Key Points

- DINOv2 reg4 (ViT-B/14) uses 518x518 inputs in timm; `forward_features` returns a token sequence shaped like `(1, 1374, 768)` (37x37=1369 patch tokens + 1 CLS + 4 registers).
- DINOv3 (ViT-B/16) in timm uses 256x256 inputs by default; `forward_features` returns `(1, 261, 768)` (16x16=256 patch tokens + 1 CLS + 4 registers).
- timm model cards recommend `timm.data.resolve_model_data_config` + `timm.data.create_transform` for model-specific preprocessing.
- `num_classes=0` exposes the pooled embedding directly, while `forward_features` yields unpooled tokens for custom pooling.

## Relevant Sections

### DINOv2 reg4 model card

- Describes a ViT with registers and shows `forward_features` returning unpooled tokens and `forward_head` for pooled embeddings.
- Provides example output token shape, which matches CLS + 4 register tokens + patch tokens for the 518x518 input size.

### DINOv3 model card

- Shows `forward_features` returning unpooled tokens and `forward_head` for pooled embeddings.
- Example token shape aligns with CLS + 4 register tokens + patch tokens at 256x256 resolution.

## Connections

- **Related concepts**: `docs/concepts/finetuning-dinov3.md`

## Raw Notes

- DINOv2 reg4 card: https://huggingface.co/timm/vit_base_patch14_reg4_dinov2.lvd142m
- DINOv3 card: https://huggingface.co/timm/vit_base_patch16_dinov3.lvd1689m
