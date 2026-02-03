## 0. Package & Infrastructure Setup

- [ ] 0.1 Create experiment directory `users/anthony/experiments/001-unwrapping/`
- [ ] 0.2 Initialize uv package with `pyproject.toml` (dependencies: torch, wildlife-datasets, wildlife-tools, scipy, etc.)
- [ ] 0.3 Create package structure: `src/unwrapping/` with `__init__.py`
- [ ] 0.4 Create `jobs/` directory with sbatch templates
  - Reference: `birdclef-2026/user/anthony/experiments/001-encoder-benchmark/sbatch/run-lora-finetune.sbatch`
  - Must set `UV_PROJECT_ENVIRONMENT=${TMPDIR}/${SLURM_JOB_ID}/.venv` (venv on local NVMe, not home disk)
  - Must set `UV_LINK_MODE=copy` (avoid hardlink failures between filesystems)
  - Must set `HF_HOME=~/scratch/animalclef-2026/.cache/huggingface`
- [ ] 0.5 Create `~/scratch/animalclef-2026/` directory structure for outputs and caches

## 1. Data Setup

- [ ] 1.1 Download SealID dataset from [Fairdata](https://etsin.fairdata.fi/dataset/22b5191e-f24b-4457-93d3-95797c900fc0/data) (full_images.zip)
- [ ] 1.2 Load via `wildlife_datasets.datasets.SealID(root, img_load='full_mask')`
- [ ] 1.3 Verify dataset loads correctly; check `dataset.df` for gallery/query splits (`original_split_reid`)
- [ ] 1.4 Visualize a few samples with masks applied

## 2. Surface Normal Estimation

- [ ] 2.1 Implement `src/unwrapping/normals.py` with Metric3Dv2 wrapper
- [ ] 2.2 Create CLI script `scripts/extract_normals.py`
- [ ] 2.3 Create `jobs/extract_normals.sbatch` for batch processing
- [ ] 2.4 Test on a few SealID images; visualize normals (RGB encoding)
- [ ] 2.5 Run sbatch job to process all SealID images; cache normals as .npy files
- [ ] 2.6 Verify normals look reasonable on masked seal regions

## 3. UV Mapping Network

- [ ] 3.1 Create `src/unwrapping/uv_network.py`
- [ ] 3.2 Implement Fourier positional encoding layer
- [ ] 3.3 Implement 6-layer MLP: (encoded_pos, normals) → (u, v)
- [ ] 3.4 Implement isometry loss (local distance preservation)
- [ ] 3.5 Implement partial derivative clipping
- [ ] 3.6 Unit test: verify network forward pass and gradient flow

## 4. Training Loop

- [ ] 4.1 Create `scripts/train_uv.py` for per-image training (self-supervised)
- [ ] 4.2 Implement learning rate schedule (100 epochs pretrain + 300 train, cosine annealing)
- [ ] 4.3 Add checkpointing and logging to `artifacts/`
- [ ] 4.4 Create `jobs/train_uv.sbatch` for batch training
- [ ] 4.5 Test training on a single image; verify loss decreases
- [ ] 4.6 Run sbatch job to train UV mapping for all images

## 5. Texture Unwrapping

- [ ] 5.1 Create `src/unwrapping/unwrap.py`
- [ ] 5.2 Implement Delaunay triangulation on UV coordinates
- [ ] 5.3 Implement barycentric interpolation for color mapping
- [ ] 5.4 Generate unwrapped texture image from trained UV mapping
- [ ] 5.5 Visualize unwrapped textures; qualitatively check pattern alignment

## 6. Feature Matching Evaluation

- [ ] 6.1 Implement `src/unwrapping/evaluate.py` with DiskExtractor + MatchLightGlue
- [ ] 6.2 Create `scripts/evaluate.py` CLI
- [ ] 6.3 Create `jobs/evaluate.sbatch` for evaluation
- [ ] 6.4 Run baseline evaluation on original images (target: ~12.7% mAP)
- [ ] 6.5 Run evaluation on unwrapped textures (target: ~15.4% mAP)
- [ ] 6.6 Compare results to paper: target +2.7 mAP / +5.4% Top-1

## 7. Documentation

- [ ] 7.1 Write experiment proposal following template (`001-unwrapping/proposal.md`)
- [ ] 7.2 Document results and observations (`001-unwrapping/results.md`)
- [ ] 7.3 Note any deviations from paper and potential improvements

## Dependencies

- Task 0 (package setup) must complete first
- Task 1 (data) and Task 3 (UV network code) can proceed in parallel after Task 0
- Task 2 (normals) depends on Tasks 0 and 1
- Task 4 (training) depends on Tasks 2 and 3
- Task 5 (unwrapping) depends on Task 4
- Task 6 (evaluation) depends on Tasks 1 and 5 (baseline eval 6.4 can run with just Task 1)
