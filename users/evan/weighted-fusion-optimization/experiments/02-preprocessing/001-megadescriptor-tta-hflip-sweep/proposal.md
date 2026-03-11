# Proposal: 001-megadescriptor-tta-hflip-sweep

**Status**: proposed
**Created**: 2026-03-01
**Author**: evan

## Hypothesis

Compared with no TTA and hflip-only TTA, enabling both horizontal and vertical embedding TTA (`global.tta_hflip=true`, `global.tta_vflip=true`) will improve retrieval robustness and validation clustering quality for the global-only MegaDescriptor A0 pipeline.

## Background

The current best A0 baseline in this workspace is `01-baseline/001-baseline-megadescriptor` (no local matching, no calibration, connected-components backend). This sweep isolates embedding-side TTA at global similarity construction time.

Prior legacy species-specific sweeps suggested hflip TTA can help some settings and hurt others, so this should be re-checked on the current all-dataset A0 baseline (including `TexasHornedLizards` test-only rows) and extended to include vflip.

## Method

### Sweep Settings

1. `tta-off` (`global.tta_hflip=false`, `global.tta_vflip=false`)
2. `tta-hflip` (`global.tta_hflip=true`, `global.tta_vflip=false`)
3. `tta-hflip-vflip` (`global.tta_hflip=true`, `global.tta_vflip=true`)

All other settings remain fixed to the `001-baseline-megadescriptor-a0` structure.

### Setup

| Component | Details |
|-----------|---------|
| Data | `LynxID2025`, `SalamanderID2025`, `SeaTurtleID2022`, `TexasHornedLizards`; nested tuning enabled |
| Compute | 1x GPU, SLURM array `0-2`, ~3 hours each |
| Dependencies | `animalclef_pipeline`, MegaDescriptor (`hf-hub:BVRA/MegaDescriptor-L-384`) |
| Code | `src/animalclef_pipeline/embed/pipeline.py`, `src/animalclef_pipeline/stages/embed_stage.py`, `src/animalclef_pipeline/run_experiment.py` |

### Evaluation

Primary:
- Validation `ari_selected`
- Validation `pairwise_f1`
- Validation `bcubed_f1`

Secondary:
- Test cluster profile shifts (`n_clusters_test`, singleton rate, largest cluster share)
- Runtime overhead from TTA

### Success Criteria

- **Confirm if**: `tta-hflip-vflip` improves weighted validation ARI versus both `tta-off` and `tta-hflip` without materially worsening Salamander fragmentation.
- **Reject if**: weighted validation ARI drops versus `tta-hflip` or quality gains are limited to one subset while others regress.

## Limitations

- `TexasHornedLizards` has no local train labels, so there is no validation metric for that subset.
- This isolates global-only behavior; conclusions may not transfer directly to local-matching-enabled pipelines.
