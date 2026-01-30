# Experiment 001: Pelage Pattern Unwrapping

## Hypothesis

Surface normal-guided UV mapping can flatten 3D fur patterns onto a canonical 2D plane, normalizing pose variations and improving feature matching for animal re-identification.

## Method

This experiment reproduces the pipeline from "Unsupervised Pelage Pattern Unwrapping for Animal Re-identification" (Algasov et al. 2025) on the SealID dataset.

### Pipeline Overview

1. **Surface Normal Estimation**: Extract surface normals from seal images using Metric3Dv2 ViT-Small
2. **UV Mapping**: Train a per-image MLP to map (x, y, normals) → (u, v) coordinates while preserving isometry
3. **Texture Unwrapping**: Use Delaunay triangulation to remap image colors to UV space
4. **Evaluation**: Compare DISK+LightGlue re-ID performance on original vs unwrapped images

### Key Technical Details

- **Fourier positional encoding**: `[sin(2^k * π * x), cos(2^k * π * x)]` for k=0..L-1, L=10
- **MLP architecture**: 6 layers, 256 hidden units, ReLU activations
- **Isometry loss**: Preserves local distances between 3D surface and UV space
- **Training schedule**: 100 pretrain epochs + 300 main epochs, cosine annealing LR

## Expected Results

| Metric | Baseline (Original) | Unwrapped | Δ |
|--------|---------------------|-----------|---|
| mAP | 12.7% | 15.4% | +2.7 |
| Top-1 | - | - | +5.4% |

## Success Criteria

- Reproduce approximately +2.7 mAP improvement on SealID test split
- Validate qualitatively that unwrapped textures show aligned pattern features

## Resources

- 1 GPU for normal extraction (~1 hour for full dataset)
- 1 GPU for UV training (~2 hours total, ~15s per image × 400 epochs)
- 1 GPU for evaluation (~30 minutes)

## Progress Log

### 2026-01-30: MLP training optimization + TensorBoard

**Changes made:**

1. **GPU pre-loading** (`scripts/train_uv.py`): Pre-compute all foreground
   coords and normals once, move to GPU before the epoch loop. Eliminates
   400× `np.where`, `np.random.choice`, and CPU→GPU transfers per image.
   Subsampling now uses `torch.randperm` on GPU.

2. **TensorBoard logging** (`scripts/train_uv.py`): Added `SummaryWriter` to
   `train` command. Logs every 10 epochs: total/smoothness/isometry loss.
   Per-image summary: seconds_per_image, epochs_per_second, final_loss,
   foreground_pixels, GPU utilization/memory, convergence_epoch (first epoch
   within 1.1× final loss).

3. **Pair sampling cap** (`src/unwrapping/uv_network.py`): Increased `n_pairs`
   cap from 10k to 50k in both `compute_isometry_loss` and
   `compute_smoothness_loss` for better loss signal with larger batches.

4. **Dependencies**: Added `tensorboard` and `nvidia-ml-py` to `pyproject.toml`.

5. **Removed** standalone `sample_pixels` function (replaced by GPU pre-loading).

**Issues encountered:**

- **`torch.cuda.utilization()` crash**: Requires `nvidia-ml-py` (pynvml) which
  wasn't installed. Fixed by adding the dependency and wrapping the call in
  `try/except` for robustness. (Job 3640626 failed.)

- **CUDA OOM on full-batch training**: Plan assumed foreground pixels would be
  ~50k-200k, but some images have 3M+ pixels (e.g., image `aayvnn` had
  3,176,069 foreground pixels). `batch_size: 0` caused OOM on V100 16GB.
  Changed to `batch_size: 32768` (8× original 4096). (Job 3641413 failed.)

- **Working run**: Job 3641417 running successfully. Processing ~20-60s/image
  depending on foreground size, 2080 total images.

## References

- Paper: "Unsupervised Pelage Pattern Unwrapping for Animal Re-identification" (Algasov et al. 2025)
- Dataset: [SealID on Fairdata](https://etsin.fairdata.fi/dataset/22b5191e-f24b-4457-93d3-95797c900fc0/data)
- Metric3D: https://github.com/YvanYin/Metric3D
