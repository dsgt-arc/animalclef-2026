# Proposal: 007-keypoint-budget-sweep

**Status**: proposed
**Created**: 2026-02-23
**Author**: evan

## Hypothesis

Increasing local keypoint budgets can improve ARI by increasing match coverage, but gains saturate and can reverse due to noisier correspondences and higher runtime. The optimal operating point for this pipeline is likely dataset-dependent and should be selected from a controlled grid.

## Background

Baseline submission config is `experiments/kaggle-submission-best-b300/config.yaml` (`k=300`, `b=300`, mutual KNN, weighted fusion).

In this codebase:

- `local.local_max_kp` controls `max_num_keypoints` for wildlife-tools LightGlue channels (`wt_superpoint_lg`, `wt_aliked_lg`, `wt_disk_lg`) in `src/animalclef_pipeline/local_wildlife_tools.py`.
- `local.kornia_max_kp` controls `num_features` for Kornia channels in `src/animalclef_pipeline/local_kornia.py`.

External references support this design:

- wildlife-tools extractor docs define `max_num_keypoints` as the key local budget control.
- wildlife-tools similarity docs define `MatchLightGlue(features=...)` channels used by this pipeline.
- Kornia docs define `KeyNetAffNetHardNet(num_features=...)` and `DISK(..., n=...)` style feature-count controls.

## Method

### Approach

Run a 3x3 grid over keypoint budgets while keeping all non-keypoint settings fixed to the b300 baseline.

### Sweep Settings

- `local_max_kp` in `{512, 1024, 2048}`
- `kornia_max_kp` in `{1024, 2048, 4096}`

9 total runs:

1. `lg0512-k1024`
2. `lg0512-k2048`
3. `lg0512-k4096`
4. `lg1024-k1024`
5. `lg1024-k2048` (baseline keypoint setting)
6. `lg1024-k4096`
7. `lg2048-k1024`
8. `lg2048-k2048`
9. `lg2048-k4096`

### Setup

| Component | Details |
|-----------|---------|
| Data | AnimalCLEF 2026 local metadata, all datasets (`data.datasets: []`) |
| Compute | 1 GPU, 8 CPU cores, 64 GB RAM, SLURM array of 9 jobs |
| Dependencies | `wildlife-tools`, `kornia`, `torch`, `uv` |
| Code | `src/animalclef_pipeline/local_wildlife_tools.py`, `src/animalclef_pipeline/local_kornia.py`, `src/animalclef_pipeline/main.py` |

### Procedure

1. Submit `train.sbatch` (array 0-8).
2. For each run, collect `summary.json` and per-dataset `diagnostics.json`.
3. Compare ARI, pairwise F1, singleton rate, and runtime.
4. Select the best Pareto point (quality vs compute), not just highest single ARI.

### Variables

- **Independent**: `local.local_max_kp`, `local.kornia_max_kp`
- **Dependent**: per-dataset ARI, pairwise F1, B-cubed F1, clusters/singletons, runtime
- **Controlled**: retrieval (`k=300`, `b=300`, mutual), fusion method, channels, preprocessing, seed

## Evaluation

### Metrics

| Metric | Description |
|--------|-------------|
| ARI (`val.ari_selected`) | validation clustering agreement |
| Pairwise F1 | pair-level merge quality |
| B-cubed F1 | item-level cluster quality |
| #Clusters / #Singletons | fragmentation signal |
| Runtime (s) | compute cost |

### Baseline

`lg1024-k2048` (matches `experiments/kaggle-submission-best-b300/config.yaml`).

### Success Criteria

- **Confirm if**: at least one non-baseline keypoint setting improves macro ARI without severe runtime blow-up.
- **Reject if**: improvements are negligible/noisy and baseline remains best quality-cost point.

## Limitations

- High keypoint budgets may increase false correspondences and over-connection.
- Texas dataset lacks labeled train split; calibration/validation metrics may be unavailable.

## External References

- wildlife-tools features reference: https://wildlifedatasets.github.io/wildlife-tools/reference_features/
- wildlife-tools similarity reference: https://wildlifedatasets.github.io/wildlife-tools/reference_similarity/
- wildlife-tools WildFusion example docs: https://wildlifedatasets.github.io/wildlife-tools/wildfusion/
- Kornia feature docs: https://kornia.readthedocs.io/en/latest/feature.html
