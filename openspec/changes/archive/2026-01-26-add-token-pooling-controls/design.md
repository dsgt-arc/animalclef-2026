## Context
The current pipelines depend on timm defaults for pooled outputs, which differ between DINOv2 (CLS token) and DINOv3 (avg patch pooling in EVA). DINO publications describe token-level behavior, including register tokens and dense patch features, so experiments need explicit control over which tokens are pooled and how.

## Goals / Non-Goals
- Goals:
  - Expose token source and reduction controls in the CLI for global extractors.
  - Preserve existing default behavior when no new flags are supplied.
  - Record token pooling configuration in artifacts to prevent cache collisions.
- Non-Goals:
  - Retrain models or change dataset preprocessing.
  - Add new similarity metrics unrelated to token pooling.

## Decisions
- Decision: Add `--token-source` (auto|cls|patch|reg|prefix|all) and `--token-reduce` (auto|avg|max|avgmax|first) CLI options.
  - Rationale: Matches the token categories described in DINOv2/DINOv3 while keeping defaults intact via `auto`.
- Decision: Implement a pooling wrapper that calls `model.forward_features` and aggregates tokens based on `num_prefix_tokens`, `num_reg_tokens`, and `has_class_token` attributes.
  - Rationale: Keeps pooling consistent across VisionTransformer and EVA models without changing timm internals.
- Decision: Validate token-source selections against the extractor capabilities and error when unsupported (e.g., reg tokens absent).
  - Rationale: Prevents silent misconfiguration during experiments.
- Decision: Include token pooling settings in artifact filenames and JSON metadata.
  - Rationale: Avoids collisions when running multiple token-pooling variants on the same split.

## Alternatives Considered
- Use only timm `global_pool` options (token/avg/max) without explicit token selection.
  - Rejected because it cannot isolate register tokens or prefix-only pooling.
- Return full token sequences and pool externally.
  - Rejected because existing pipelines expect fixed-size vectors and would require broad refactors.

## Risks / Trade-offs
- Token pooling defaults must match existing behavior to avoid changing baselines.
- Some models may not expose token metadata; validation should fail early to avoid incorrect pooling.

## Migration Plan
- Default `auto` settings map to existing pooled outputs (DINOv2 CLS, DINOv3 patch avg, others unchanged).
- Artifact filenames gain a token pooling suffix only when non-default options are used.

## References
- https://arxiv.org/abs/2304.07193
- https://arxiv.org/abs/2508.10104
- https://github.com/huggingface/pytorch-image-models
- https://medium.com/@imabhi1216/dinov3-explained-the-game-changing-vision-transformer-thats-redefining-computer-vision-cd63646141e6
