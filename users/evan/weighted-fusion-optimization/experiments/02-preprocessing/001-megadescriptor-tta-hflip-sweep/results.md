# Results: 001-megadescriptor-tta-hflip-sweep

**Date Completed**: 2026-03-01 (UTC, registry timestamps `2026-03-01T20:33:55.564105+00:00`, `2026-03-01T20:36:59.190950+00:00`, `2026-03-01T20:41:43.021931+00:00`)
**Author**: evan

## Summary

This 3-way TTA sweep completed on the A0 MegaDescriptor global-only pipeline.

Main outcome:
- Salamander validation metrics improved as TTA increased (`tta-hflip-vflip` best on Salamander ARI/Pairwise/BCubed).
- Cross-dataset weighted metrics regressed with TTA, driven primarily by SeaTurtle degradation (especially with `tta-hflip-vflip`) and Lynx F1 degradation.
- Runtime cost increased sharply with TTA (`+75.6%` for `tta-hflip`, `+217.9%` for `tta-hflip-vflip` vs `tta-off`).

**Verdict**: reject TTA as all-dataset default in this A0 setting; keep `tta-off` for balanced performance.

## Sweep Table

| Setting | global.tta_hflip | global.tta_vflip | Runtime (s) | Macro ARI | Weighted ARI | Macro Pairwise F1 | Weighted Pairwise F1 | Macro BCubed F1 | Weighted BCubed F1 | Notes |
|---------|-------------------|-------------------|-------------|-----------|--------------|-------------------|----------------------|-----------------|--------------------|-------|
| tta-off | false | false | 78 | 0.3283 | 0.5350 | 0.3982 | 0.5649 | 0.6128 | 0.6988 | control (A0 baseline replica) |
| tta-hflip | true | false | 137 | 0.3263 | 0.5306 | 0.3390 | 0.5395 | 0.5442 | 0.6765 | Salamander slight gain, overall weighted regression |
| tta-hflip-vflip | true | true | 248 | 0.3255 | 0.5023 | 0.3399 | 0.5121 | 0.5415 | 0.6476 | best Salamander subset, worst overall weighted metrics |

## Analysis

### Quantitative deltas vs control (`tta-off`)

- `tta-hflip`:
  - Runtime: `+59s` (`+75.6%`)
  - Weighted ARI: `-0.0044`
  - Weighted Pairwise F1: `-0.0254`
  - Weighted BCubed F1: `-0.0223`
- `tta-hflip-vflip`:
  - Runtime: `+170s` (`+217.9%`)
  - Weighted ARI: `-0.0327`
  - Weighted Pairwise F1: `-0.0529`
  - Weighted BCubed F1: `-0.0512`

### Salamander cluster behavior (why so many clusters)

Validation (nested eval) stays highly fragmented in all runs:
- `tta-off`: `pred_n_clusters=52`, singleton rate `0.8462`
- `tta-hflip`: `pred_n_clusters=53`, singleton rate `0.8491`
- `tta-hflip-vflip`: `pred_n_clusters=51`, singleton rate `0.8235`

Test clustering is even more fragmented:
- `tta-off`: `611` clusters from `689` images, singleton rate `0.9558`
- `tta-hflip`: `597` clusters, singleton rate `0.9531`
- `tta-hflip-vflip`: `527` clusters, singleton rate `0.9355`

Interpretation for this sweep: high Salamander cluster counts are expected from the current operating mode, not a run failure.
- `local.skip_matching=true` and no local channels (`wildlife_tools=[]`, `kornia=[]`), so clustering relies only on global embedding similarity.
- Clustering backend is connected components with high tuned Salamander threshold (`0.9` in all 3 runs), which biases toward precision and disconnected graphs.
- Validation cross-identity edge rates are very high for Salamander (`~0.967`), so threshold tuning remains conservative and leaves many singletons.

### Dataset trade-off pattern

- Lynx: ARI rises with `tta-hflip-vflip` (`0.0589 -> 0.0958`) but Pairwise/BCubed F1 remain far below control.
- Salamander: monotonic gains with stronger TTA (`ari_selected 0.1870 -> 0.2040`).
- SeaTurtle: `tta-hflip-vflip` materially regresses all validation metrics and dominates weighted-score decline.

Expected comparison source:
- `experiments/02-preprocessing/001-megadescriptor-tta-hflip-sweep/artifacts/tta-off/summary.json`
- `experiments/02-preprocessing/001-megadescriptor-tta-hflip-sweep/artifacts/tta-hflip/summary.json`
- `experiments/02-preprocessing/001-megadescriptor-tta-hflip-sweep/artifacts/tta-hflip-vflip/summary.json`

## Artifacts

| Type | Location |
|------|----------|
| Logs | `experiments/02-preprocessing/001-megadescriptor-tta-hflip-sweep/artifacts/slurm-*.out` |
| Run outputs | `experiments/02-preprocessing/001-megadescriptor-tta-hflip-sweep/artifacts/{tta-off,tta-hflip,tta-hflip-vflip}` |
| Job IDs | `27264` (final 3-way array `0-2`), earlier `27262` partial control run |
| Registry | `experiments/02-preprocessing/001-megadescriptor-tta-hflip-sweep/artifacts/experiment_registry.jsonl` |

## Next Steps

- [x] Submit `train.sbatch`
- [x] Populate metrics and deltas from `summary.json` and SLURM logs
- [x] Decide default for this A0 all-dataset setting (`tta-off`)
- [ ] If Salamander-only objective is prioritized, run a focused sweep that combines `tta-hflip-vflip` with less-fragmented graph settings (`k/b/threshold`) and/or local channels
