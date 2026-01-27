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

## References

- Paper: "Unsupervised Pelage Pattern Unwrapping for Animal Re-identification" (Algasov et al. 2025)
- Dataset: [SealID on Fairdata](https://etsin.fairdata.fi/dataset/22b5191e-f24b-4457-93d3-95797c900fc0/data)
- Metric3D: https://github.com/YvanYin/Metric3D
