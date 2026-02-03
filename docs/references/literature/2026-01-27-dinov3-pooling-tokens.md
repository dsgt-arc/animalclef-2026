# Reference: DINOv3 pooling and token guidance

**Source**:
- https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m
- https://huggingface.co/docs/transformers/model_doc/dinov3
**Date Captured**: 2026-01-27
**Type**: documentation

## Summary

The DINOv3 model card and Hugging Face documentation describe how DINOv3 ViTs expose class, register, and patch tokens, along with practical guidance for global vs dense usage. For global tasks, the model card highlights class-token based classifiers and a class-token + mean-patch option, while the docs explain how to extract CLS, registers, and patches and note that CLS is commonly used for classification and retrieval. Register tokens are described as dedicated memory slots intended to reduce patch-token artifacts and improve dense prediction tasks.

## Key Points

- DINOv3 ViTs output a class token plus register and patch tokens; images should be sized to multiples of the 16x16 patch size to avoid cropping.
- Model card guidance for classification uses class-token k-NN/logistic regression, and also suggests a linear head over class token + average patch tokens.
- HF docs note CLS is commonly used for classification and retrieval; registers are memory slots for global information that help dense tasks; patch tokens are for dense prediction.
- `pooler_output` is the processed CLS token, while raw CLS is available as `last_hidden_state[:, 0]`.

## Relevant Sections

### Model card: Uses and token outputs

- The model card lists class-token based k-NN and logistic regression, and a linear classifier on class + mean patch tokens for classification.
- DINOv3 ViTs return class, patch, and register tokens and use patch size 16; inputs not divisible by 16 are cropped.

### HF docs: Notes on token splitting

- The docs show how to split `last_hidden_state` into CLS, register, and patch tokens, and explain the intent of register tokens.
- `pooler_output` is described as the processed CLS token, while CLS and patch tokens can be taken directly from `last_hidden_state`.

## Connections

- **Related concepts**: `docs/concepts/finetuning-dinov3.md`

## Raw Notes

- Model card: https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m
- HF docs: https://huggingface.co/docs/transformers/model_doc/dinov3
