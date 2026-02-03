# Change: Add token pooling controls for DINO experiments

## Why
Current DINOv2/DINOv3 runs always use the default pooled output from timm, which prevents comparing CLS, patch, and register token strategies described in the DINO papers. Researchers need explicit control over token selection and reduction while keeping defaults stable for existing baselines.

## What Changes
- Add CLI flags to select token source and reduction for global extractors across knn, fusion, and tune-mu commands.
- Introduce a token pooling wrapper that can aggregate CLS, patch, register, or prefix tokens using configurable reductions.
- Record token pooling selections in timing and results metadata, and include them in artifact filenames to avoid cache collisions.
- Add DINOv2 reg4 extractor aliases so register-token pooling can be exercised for DINOv2 models.
- Update CLI examples and validation to document supported token pooling options.

## Impact
- Affected specs: wildfusion-baseline
- Affected code: `users/evan/src/wildfusion_baseline/cli/*.py`, `users/evan/src/wildfusion_baseline/config.py`, `users/evan/src/wildfusion_baseline/pipelines.py`, `users/evan/src/wildfusion_baseline/extractors.py`, `users/evan/src/wildfusion_baseline/tasks/*`
- Operational: adds new CLI flags and new artifact naming for token pooling experiments

## References
- https://arxiv.org/abs/2304.07193
- https://arxiv.org/abs/2508.10104
- https://github.com/huggingface/pytorch-image-models
- https://medium.com/@imabhi1216/dinov3-explained-the-game-changing-vision-transformer-thats-redefining-computer-vision-cd63646141e6
