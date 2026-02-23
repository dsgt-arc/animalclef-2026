# Proposal: 001-descriptor-matcher-ari

**Status**: proposed
**Created**: 2026-02-22
**Author**: evan

## Hypothesis

Descriptor + matcher choice changes ARI materially, and the relative impact differs by dataset (`LynxID2025`, `SalamanderID2025`, `SeaTurtleID2022`).

## Background

The 2025 first-place report uses a coarse-to-fine stack (global shortlist + local verification), and reports gains from combining multiple local channels with weighted aggregation.  
This experiment isolates channel families to quantify how each descriptor + matcher contributes to validation ARI in the clustering pipeline.

## Method

### Approach

Run all datasets with fixed retrieval/fusion settings while changing local-channel sets:

1. global only
2. wildlife-tools `SuperPoint + LightGlue`
3. wildlife-tools `ALIKED + LightGlue`
4. wildlife-tools `DISK + LightGlue`
5. Kornia `KeyNetAffNetHardNet + AdaLAM`
6. Kornia `DISK + AdaLAM`
7. mixed multi-channel (wildlife-tools + Kornia)

### Setup

| Component | Details |
|-----------|---------|
| Data | AnimalCLEF 2026 local metadata, all datasets (`data.datasets: []`) |
| Compute | 1 GPU, 8 CPU cores, SLURM array (7 tasks) |
| Dependencies | `wildlife-tools`, `kornia`, `torch`, `uv` |
| Code | `src/animalclef_pipeline/main.py`, `src/animalclef_pipeline/local_wildlife_tools.py`, `src/animalclef_pipeline/local_kornia.py` |

### Procedure

1. Submit `train.sbatch`.
2. Collect per-config `summary.json` and per-dataset `diagnostics.json`.
3. Compare ARI and cluster fragmentation per dataset.

### Variables

- **Independent**: `local.wildlife_tools_channels`, `local.kornia_channels`
- **Dependent**: per-dataset ARI (`val.ari_selected`), pairwise F1, cluster counts
- **Controlled**: global descriptor, retrieval graph, calibration, seed, clustering backend

## Evaluation

### Metrics

| Metric | Description |
|--------|-------------|
| ARI | primary ranking metric for validation clustering agreement |
| Pairwise F1 | edge-level precision/recall balance |
| B-cubed F1 | assignment-level cluster quality |
| #Clusters / #Singletons | over-segmentation proxy |

### Baseline

`global-only` config in this sweep.

### Success Criteria

- **Confirm if**: at least one local matcher family materially improves ARI vs global-only on each labeled dataset.
- **Reject if**: channel additions do not improve ARI or only improve one dataset while regressing others heavily.

## Limitations

- `TexasHornedLizards` has no local train labels, so validation ARI is unavailable for that dataset.
- Runtime differences can be large across channels and may affect overnight completion.
