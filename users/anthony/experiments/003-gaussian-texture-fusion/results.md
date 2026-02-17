# Results: Gaussian Texture Fusion on Fauna Meshes

**Date Completed**: TBD (in progress)
**Author**: anthony

## Summary

Multi-view surfel fusion degrades spot visibility as more views are combined, due to pose misalignment in canonical coordinate mapping.

**Verdict**: inconclusive (fusion pipeline works mechanically, but pose accuracy limits texture quality)

## Sharpness vs N-views Diagnostic (2026-02-16)

### Setup
- 33 surfel `.npz` files for lynx_006, rendered via scatter point cloud at fixed viewpoint (az=45, el=15)
- N-view levels: [1, 2, 4, 8, 16, 33], 3 random subset trials per level
- Two modes: normal color and high-contrast (grayscale + sigmoid, gain=10)

### Quantitative (Laplacian Variance)

Laplacian variance **increases** with N — opposite of expected. Metric measures dot density/noise edges, not spot clarity. **Not a useful metric for this task.**

| N views | Sharpness (mean, normal) | Sharpness (mean, high-contrast) |
|---------|--------------------------|--------------------------------|
| 1       | ~2,462                   | ~13,091                        |
| 2       | ~10,447                  | ~17,618                        |
| 4       | ~7,912                   | ~24,808                        |
| 8       | ~26,963                  | ~79,714                        |
| 16      | ~32,293                  | ~92,132                        |
| 33      | 36,523                   | 104,140                        |

### Qualitative (Visual Inspection)

**Normal color mode:**
- N=1: Clear fur tones, spots/stripes visible on body and tail
- N=2-4: Spots still readable, but color conflicts (different white balance across views) create speckle
- N=8+: Salt-and-pepper noise from conflicting colors destroys all pattern. Looks like TV static in lynx shape
- N=33: Uniform colored noise, no spots visible

**High-contrast mode (grayscale + sigmoid):**
- N=1: Very clear black/white spot pattern
- N=4: Spots still readable but speckle starting — views disagree on dark vs light
- N=8+: Pattern interference destroys spots even without color information
- Confirms pose misalignment, not just color disagreement

### Key Insight

The problem is **not just color/white balance** — even after removing color via high contrast, views disagree on which canonical positions are dark vs light. This means the Fauna 3D mapping places each image's spots at slightly different canonical coordinates. The spots destructively interfere rather than reinforcing.

### Data Note: CzechLynx Segmentation Masks

The `metadata.csv` contains COCO-format RLE segmentation masks (column: `mask`). Decode with:
```python
from pycocotools import mask as mask_utils
import json
binary_mask = mask_utils.decode(json.loads(row['mask']))  # [H, W] uint8
```
These are at **original image resolution**, not the 256x256 prepared crops. The `*_mask.png` files in experiment 002's prepared directory are all-white placeholders.

## Artifacts

| Type | Location |
|------|----------|
| Normal renders | `./artifacts/output/sharpness_diagnostic/` |
| High-contrast renders | `./artifacts/output/sharpness_diagnostic_hc/` |
| Reference images (masked HC) | `./artifacts/output/sharpness_diagnostic_hc/lynx_006_reference_hc_masked.png` |
| CSV data | `./artifacts/output/sharpness_diagnostic{,_hc}/lynx_006_sharpness_data.csv` |
| Logs | `./logs/sharpness-*.out` |

## Next Steps

- [ ] Investigate per-view canonical coordinate scatter for same spot across images
- [ ] Try weighted averaging (by viewing angle confidence) instead of painter's algorithm
- [ ] Use the RLE segmentation masks during surfel extraction to remove background contamination
- [ ] Consider pose refinement or registration step before fusion

**Leads to**: Need better canonical pose alignment or a fusion method robust to pose noise (e.g., spatial smoothing in canonical space)
