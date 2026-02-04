## 1. Implementation
- [x] 1.1 Define the SAM3 mask precompute CLI interface (dataset, data-root, mask-prompt with multi-prompt support, thresholds, device, overwrite/resume, output dirs)
- [x] 1.2 Implement COCO bbox loading for WhaleSharkID and GiraffeZebraID with coverage validation
- [x] 1.3 Implement SAM3 inference using text+box prompts (including multi-prompt text for GZGC) and per-image mask unioning
- [x] 1.4 Write mask PNGs, overlay previews, and scores.jsonl in dataset-scoped directories
- [x] 1.5 Add a smoke-test or dry-run mode for a small image subset
- [x] 1.6 Update README documentation for mask precompute usage and output contract
