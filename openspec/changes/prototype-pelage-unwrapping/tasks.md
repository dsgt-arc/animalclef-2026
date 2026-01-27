## 1. Data Setup

- [ ] 1.1 Download SealID dataset from [Fairdata](https://etsin.fairdata.fi/dataset/22b5191e-f24b-4457-93d3-95797c900fc0/data) (full_images.zip)
- [ ] 1.2 Load via `wildlife_datasets.datasets.SealID(root, img_load='full_mask')`
- [ ] 1.3 Verify dataset loads correctly; check `dataset.df` for gallery/query splits (`original_split_reid`)
- [ ] 1.4 Visualize a few samples with masks applied

## 2. Surface Normal Estimation

- [ ] 2.1 Create wrapper script for Metric3Dv2 inference (`scripts/extract_normals.py`)
- [ ] 2.2 Test on a few SealID images; visualize normals (RGB encoding)
- [ ] 2.3 Batch process all SealID images; cache normals as .npy files
- [ ] 2.4 Verify normals look reasonable on masked seal regions

## 3. UV Mapping Network

- [ ] 3.1 Implement Fourier positional encoding layer
- [ ] 3.2 Implement 6-layer MLP: (encoded_pos, normals) → (u, v)
- [ ] 3.3 Implement isometry loss (local distance preservation)
- [ ] 3.4 Implement partial derivative clipping
- [ ] 3.5 Unit test: verify network forward pass and gradient flow

## 4. Training Loop

- [ ] 4.1 Create per-image training script (self-supervised, single image at a time)
- [ ] 4.2 Implement learning rate schedule (100 epochs pretrain + 300 train, cosine annealing)
- [ ] 4.3 Add checkpointing and logging
- [ ] 4.4 Test training on a single image; verify loss decreases

## 5. Texture Unwrapping

- [ ] 5.1 Implement Delaunay triangulation on UV coordinates
- [ ] 5.2 Implement barycentric interpolation for color mapping
- [ ] 5.3 Generate unwrapped texture image from trained UV mapping
- [ ] 5.4 Visualize unwrapped textures; qualitatively check pattern alignment

## 6. Feature Matching Evaluation

- [ ] 6.1 Set up `wildlife_tools.features.DiskExtractor` + `wildlife_tools.similarity.MatchLightGlue`
- [ ] 6.2 Use `wildlife_datasets.metrics.mean_average_precision` for mAP computation
- [ ] 6.3 Compute baseline metrics on original images (target: ~12.7% mAP)
- [ ] 6.4 Compute metrics on unwrapped textures (target: ~15.4% mAP)
- [ ] 6.5 Compare results to paper: target +2.7 mAP / +5.4% Top-1

## 7. Documentation

- [ ] 7.1 Write experiment proposal following template (`001-unwrapping/proposal.md`)
- [ ] 7.2 Document results and observations (`001-unwrapping/results.md`)
- [ ] 7.3 Note any deviations from paper and potential improvements

## Dependencies

- Task 2 depends on Task 1 (need data)
- Task 3 can proceed in parallel with Task 2
- Task 4 depends on Tasks 2 and 3
- Task 5 depends on Task 4
- Task 6 depends on Tasks 1 and 5 (and 6.3 can run early with just Task 1)
