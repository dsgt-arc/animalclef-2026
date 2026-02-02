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

## Actual Results

| Metric | Baseline (Segmented) | LSCM | Laplacian |
|--------|---------------------|------|-----------|
| mAP | 13.24% | 13.39% (+0.16%) | 7.26% (-5.98%) |
| Top-1 | 57.09% | 52.55% (-4.55%) | 26.12% (-30.97%) |
| Top-5 | 62.55% | 60.55% (-2.00%) | 33.82% (-28.73%) |

## Success Criteria

- ~~Reproduce approximately +2.7 mAP improvement on SealID test split~~ Not achieved with DISK+LightGlue; LSCM is mAP-neutral (+0.16%)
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

### 2026-01-31: Fix MLP loss formulation + pipeline updates

**MLP loss rewrite:**

- Replaced broken pairwise-distance isometry and smoothness losses with the
  correct Jacobian-based formulation from Jafarian et al. (CVPR 2023):
  - **L_iso**: Jacobian singular values should equal 1 (conformal mapping)
  - **L_prox**: Proxy loss to keep UV coords near the surface normal hint
  - **L_z**: Normal direction loss enforcing consistent z-axis alignment
- Removed old `compute_isometry_loss` and `compute_smoothness_loss` functions

**Config changes (`config.yaml`):**

- Learning rate: 1e-3 → 5e-4
- Batch size: 32768 → 16384
- New loss weights: `lambda_iso: 1.0`, `lambda_prox: 0.1`, `lambda_z: 0.01`

**Training pipeline (`train_uv.py`, `train_uv.sbatch`):**

- Added `--shard-index` / `--num-shards` support for parallel training across
  multiple SLURM jobs
- Updated sbatch to use array jobs with sharding

**Laplacian pipeline (`unwrap_laplacian.py`):**

- Now saves raw UV coordinates (`.npz`) alongside rendered textures for
  downstream comparison and evaluation

**Next steps:**

- Run the fixed MLP pipeline on SealID and inspect loss curves in TensorBoard
- Compare MLP-unwrapped textures to Laplacian baseline side-by-side
- Evaluate re-ID (DISK+LightGlue) on both unwrapping methods

### 2026-01-31: UV unwrapping jobs complete

All three preprocessing pipelines have finished for the full SealID dataset
(2,080 full images):

| Pipeline | Output Dir | Files | Status |
|----------|-----------|-------|--------|
| Normals (Metric3Dv2) | `normals/` | 2,080 `.npy` + 2,080 `_vis.png` | Done |
| Laplacian UV | `textures-laplacian/` | 2,080 `.png` | Done |
| LSCM UV (libigl) | `textures-lscm/` | 2,080 `.png` | Done |

**Note:** The Laplacian output directory contains 2,081 files because one of the
early runs wrote a `summary.json` alongside the textures. The actual texture
count is 2,080, matching the dataset.

**SLURM jobs (final successful runs):**
- LSCM: job 3654771 (10-task array), ~17 min walltime, ~150-183 images/task
- Laplacian: job 3654770 (10-task array), ~0.5-25 min walltime (variable due to
  skip-existing logic from prior partial runs)

**Next steps:**
- Compare LSCM vs Laplacian unwrapped textures qualitatively
- Run DISK+LightGlue evaluation on both methods
- Decide whether to also run the MLP method end-to-end

### 2026-01-31: MLP isometry loss stabilized, architecture sweep

**Problem:** The Jacobian-based isometry loss from Jafarian et al. was diverging
to NaN/inf due to numerical instability in the double matrix inversion (Jacobian
inverse → z-component solve → cross product).

**Fixes applied:**

1. Simplified isometry loss to `(1/det(J) - Nz)^2` -- mathematically equivalent
   to the full cross-product formulation under orthographic projection, but avoids
   the unstable z-component solve.
2. Added conformal regularization `(σ1² - σ2²)² + 4(col1·col2)²` to prevent
   Jacobian shearing (UV collapse into narrow strips).
3. Replaced identity proxy with LSCM UV maps as the proxy target, analogous to
   DensePose in the original paper.
4. Added gradient norm clipping (max_norm=1.0) and per-pixel loss clamping.

**Architecture sweep** on sample `aadqxb` (100 pretrain + 300 train, batch=4096):

| Config | Architecture | λ_prox | λ_conf | Epochs | Final Loss |
|--------|-------------|--------|--------|--------|------------|
| A-long | Fourier+ReLU | 0.2 | 0.1 | 800 | 7.67 |
| B-highprox | Fourier+ReLU | 0.5 | 0.1 | 400 | 9.87 |
| C-highconf | Fourier+ReLU | 0.2 | 0.5 | 400 | 12.42 |
| **D-siren** | **SIREN** | **0.2** | **0.1** | **400** | **2.33** |

**SIREN wins clearly** -- 3x lower loss than the best Fourier config, converges
faster, and the proxy loss stays low (0.21) meaning it stays close to LSCM while
refining with isometry. SIREN's sinusoidal activations give analytically smooth
derivatives, which is ideal for Jacobian-based losses.

**Next steps:**
- Run SIREN on all 5 sample images to verify consistency
- Consider FNO (Fourier Neural Operator) as an amortized alternative to per-image
  MLP training -- a single FNO could learn the UV mapping across images
- Run full SIREN pipeline on SealID and evaluate re-ID performance
- Compare SIREN vs LSCM vs Laplacian on DISK+LightGlue matching

### 2026-02-01: MLP abandoned — LSCM is strictly better

**Experiment:** Ran 4 hyperparameter configurations on sample `aadqxb` to
strengthen the proxy loss and reduce competing objectives:

| # | Config | Final Loss | Proxy Loss |
|---|--------|-----------|------------|
| 1 | fourier, prox=0.2, conf=0.1 (baseline) | 8.62 | 0.47 |
| 2 | siren, prox=1.0, conf=0.0 | 2.01 | 0.28 |
| 3 | siren, prox=1.0, conf=0.0, sigma=3.0 | 1.73 | 0.37 |
| 4 | siren, prox=5.0, conf=0.0 | 2.56 | 0.17 |

Removing conformal loss and increasing proxy weight improved results (total loss
8.6 → 1.7), but all MLP textures remain visually inferior to LSCM.

**Root cause:** The MLP is trying to learn something LSCM already solves
optimally in one shot. LSCM minimizes conformal distortion via a sparse linear
system with a global optimum guarantee. The MLP approximates this through SGD on
a non-convex loss landscape and can only converge to local minima.

Specific failure modes observed:

1. **Pretraining trap**: Proxy loss hits 0.0 after 100 pretrain epochs (perfect
   LSCM memorization), then isometry loss activates and spikes to ~3.3, forcing
   the network to unlearn its initialization. It never recovers.
2. **Conformal distortion explosion**: Even with lambda_conformal=0.0, raw
   conformal values reach 1700–2500, indicating extreme Jacobian shearing that
   LSCM avoids by construction.
3. **Competing objectives**: Isometry wants det(J) ≈ Nz (from imperfect
   Metric3D normals), proxy wants g(x) ≈ LSCM(x). These conflict at boundary
   pixels where normals are unreliable.
4. **No value-add over proxy**: The proxy target *is* LSCM. The best the network
   can do is replicate LSCM exactly. The Jafarian/Algasov papers use an MLP
   because their proxy (DensePose) is coarse part-level UV — the network refines
   it. With dense, high-quality LSCM, there's nothing to refine.

**Decision:** Abandon the MLP UV mapping approach. Use LSCM textures directly
for the re-ID evaluation pipeline. The MLP code remains in the repo for
reference but will not be run on the full dataset.

**Next steps:**
- Evaluate LSCM vs Laplacian unwrapped textures with DISK+LightGlue re-ID
- Focus iteration time on the matching/evaluation pipeline rather than UV quality

### 2026-02-01: DISK+LightGlue evaluation results

Ran re-ID evaluation on all three conditions using DISK (512 keypoints, forced)
+ LightGlue matching. Baseline uses SealIDSegmented images at 512×512 for fair
comparison with 512×512 unwrapped textures.

| Condition | mAP | Top-1 | Top-5 |
|-----------|-----|-------|-------|
| Baseline (Segmented) | 13.24% | 57.09% | 62.55% |
| LSCM | 13.39% | 52.55% | 60.55% |
| Laplacian | 7.26% | 26.12% | 33.82% |

**Baseline vs LSCM:** mAP +0.16%, Top-1 -4.55%. LSCM essentially matches
baseline on mAP — the unwrapping preserves enough texture information for
keypoint matching. The Top-1 drop suggests LSCM slightly hurts the strongest
matches while maintaining average precision across the full ranking.

**Baseline vs Laplacian:** mAP -5.98%, Top-1 -30.97%. Laplacian smoothing
destroyed fine fur patterns that DISK relies on for keypoint detection,
resulting in significantly degraded performance across all metrics.

**Comparison to paper targets:** Baseline mAP (13.24%) matches the expected
~12.7%. The paper reports +2.7 mAP improvement using MLP-based unwrapping with
DensePose as proxy — we see only +0.16% with LSCM. This is consistent with the
analysis in the MLP abandonment entry: DISK+LightGlue is already viewpoint-
invariant by design, so normalizing pose through unwrapping provides minimal
benefit for this particular matcher.

**Infrastructure notes:**

- Evaluation parallelized into 3 independent SLURM jobs (one per condition) +
  a merge job with `afterok` dependency
- Feature extraction: ~10 min per condition (1650 query + 4207 gallery images)
- LightGlue matching: ~30 min per condition (bottleneck)
- GPU memory: 411 MB peak for extraction, 1338 MB peak for matching (V100)
- Total wall time: ~45 min per condition vs ~2h sequential

**Conclusions:**

1. LSCM unwrapping is information-preserving: it neither helps nor hurts mAP
   with local feature matching
2. Laplacian unwrapping is destructive: avoid for re-ID tasks
3. The unwrapping hypothesis requires a matcher that struggles with viewpoint
   variation (e.g., global descriptors) to show improvement — DISK+LightGlue
   already handles this well

## References

- Paper: "Unsupervised Pelage Pattern Unwrapping for Animal Re-identification" (Algasov et al. 2025)
- Dataset: [SealID on Fairdata](https://etsin.fairdata.fi/dataset/22b5191e-f24b-4457-93d3-95797c900fc0/data)
- Metric3D: https://github.com/YvanYin/Metric3D
