# Proposal: 008-calibration-parameter-sweep

**Status**: proposed
**Created**: 2026-02-23
**Author**: evan

## Hypothesis

Calibration sampling hyperparameters materially affect local-channel isotonic fit quality, and each dataset (Lynx, Salamander, SeaTurtle) has a different optimal operating point. Texas is expected to show no response because calibration/validation are typically unavailable.

## Background

Current baseline (`experiments/kaggle-submission-best-b300/config.yaml`) uses:

- `calibration.positive_pairs_per_id: 8`
- `calibration.hard_negative_ratio: 0.65`
- `calibration.min_pairs_per_channel: 50`

In this codebase:

- Calibration pair sampling happens in `sample_calibration_pairs(...)` (`src/animalclef_pipeline/calibration.py`).
- Isotonic fitting is gated by `min_pairs_per_channel` in `fit_isotonic_from_pairs(...)`.
- If calibrators are unavailable, local channels are skipped (`src/animalclef_pipeline/main.py`).

The wildlife-tools WildFusion docs also expose calibration fitting workflows, supporting a dedicated calibration-parameter study.

## Method

### Approach

Run dataset-specific sweeps (single dataset per config) to avoid cross-dataset interference and identify best calibration parameters per dataset.

### Profiles

- `baseline`: `positive_pairs_per_id=8`, `hard_negative_ratio=0.65`, `min_pairs_per_channel=50`
- `light`: `positive_pairs_per_id=4`, `hard_negative_ratio=0.50`, `min_pairs_per_channel=30`
- `hardneg`: `positive_pairs_per_id=8`, `hard_negative_ratio=0.80`, `min_pairs_per_channel=50`
- `posrich`: `positive_pairs_per_id=16`, `hard_negative_ratio=0.65`, `min_pairs_per_channel=80`

### Sweep Matrix

- Lynx: baseline, light, hardneg, posrich
- Salamander: baseline, light, hardneg, posrich
- SeaTurtle: baseline, light, hardneg, posrich
- Texas control: baseline only

13 total runs.

### Setup

| Component | Details |
|-----------|---------|
| Data | AnimalCLEF 2026 metadata, one dataset per run via `data.datasets` |
| Compute | 1 GPU, 8 CPU cores, 48 GB RAM, SLURM array of 13 jobs |
| Dependencies | `wildlife-tools`, `kornia`, `torch`, `scikit-learn`, `uv` |
| Code | `src/animalclef_pipeline/calibration.py`, `src/animalclef_pipeline/main.py` |

### Procedure

1. Submit `train.sbatch`.
2. For each run, inspect:
   - `diagnostics.json` calibration counts and whether local calibrators were available,
   - validation ARI/F1,
   - cluster counts/singletons.
3. Select best profile per dataset (Lynx/Salamander/SeaTurtle).
4. Keep Texas as control expectation (no calibration effect when `n_calib=0`, `n_val=0`).

### Variables

- **Independent**: calibration profile (`positive_pairs_per_id`, `hard_negative_ratio`, `min_pairs_per_channel`)
- **Dependent**: per-dataset ARI/F1, calibrator availability, cluster fragmentation
- **Controlled**: baseline retrieval (`k=300`, `b=300`), channels, fusion, preprocessing, seed

## Evaluation

### Metrics

| Metric | Description |
|--------|-------------|
| ARI (`val.ari_selected`) | validation clustering agreement |
| Pairwise F1 | pair-level clustering quality |
| B-cubed F1 | item-level clustering quality |
| `n_calib`, `n_val` | calibration/validation availability |
| channel calibrator availability | fraction of local channels retained after calibration |

### Baseline

Per-dataset `baseline` profile above.

### Success Criteria

- **Confirm if**: at least one non-baseline profile improves ARI for each of Lynx/Salamander/SeaTurtle.
- **Reject if**: baseline profile is consistently best or alternatives are unstable.

## Limitations

- Texas has no labeled train split locally; calibration sweeps are expected to be non-informative there.
- Single-seed sweep; top profiles should be re-run with extra seeds before hard adoption.

## External References

- wildlife-tools WildFusion docs (calibration workflow): https://wildlifedatasets.github.io/wildlife-tools/wildfusion/
- wildlife-tools similarity reference: https://wildlifedatasets.github.io/wildlife-tools/reference_similarity/
- Kornia feature docs (local channel context): https://kornia.readthedocs.io/en/latest/feature.html
