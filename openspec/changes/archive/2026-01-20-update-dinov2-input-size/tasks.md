## 1. Implementation
- [x] 1.1 Replace DINOv2 hard-coded `simple_transform(512, ...)` in `build_extractor_and_transform` with a timm-resolved eval transform.
- [x] 1.2 Apply the same timm-resolved DINOv2 transform in `build_pipeline` for `dinov2-vits14`, `dinov2-vitb14`, and `dinov2-vitl14`.
- [x] 1.3 Update `users/evan/README.md` to call out DINOv2's 518 x 518 preprocessing and the need to regenerate cached artifacts.
- [x] 1.4 Add a quick validation step (documented command or smoke test) that exercises a DINOv2 extractor without triggering the size assertion.
