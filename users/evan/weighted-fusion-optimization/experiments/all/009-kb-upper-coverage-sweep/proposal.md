# Proposal: 009-kb-upper-coverage-sweep

**Status**: proposed
**Created**: 2026-02-23
**Author**: evan

## Hypothesis

Raising retrieval graph coverage above the b300 baseline can improve ARI by increasing candidate connectivity and local-match opportunities, but very high coverage may over-connect clusters and increase runtime.

## Background

Baseline uses `k=300`, `b=300`, `mutual_knn=true`.

Requested settings to test rigorously:

1. `k=400`, `b=400`, `mutual=true`
2. `k=500`, `b=300`, `mutual=true`
3. `k=500`, `b=500`, `mutual=true`

In this pipeline:

- `k` controls KNN graph size (`build_knn_from_similarity`).
- `b` controls local-match shortlist (`top_b_from_knn`).
- the KNN graph itself is used as clustering connectivity in agglomerative clustering.

## Method

### Approach

Run the three requested retrieval settings with all non-retrieval parameters fixed to the `kaggle-submission-best-b300` baseline.

### Setup

| Component | Details |
|-----------|---------|
| Data | AnimalCLEF 2026 local metadata, all datasets (`data.datasets: []`) |
| Compute | 1 GPU, 8 CPU cores, 64 GB RAM, SLURM array of 3 jobs |
| Dependencies | `wildlife-tools`, `kornia`, `torch`, `uv` |
| Code | `src/animalclef_pipeline/retrieval.py`, `src/animalclef_pipeline/main.py`, `src/animalclef_pipeline/cluster_agglo.py` |

### Procedure

1. Submit `train.sbatch`.
2. Compare ARI and graph diagnostics from `diagnostics.json`.
3. Evaluate coverage and fragmentation changes:
   - `pair_counts.test_knn_pairs`
   - `pair_counts.test_local_pairs`
   - `graph.mean_degree`
   - `#clusters` and `#singletons`

### Variables

- **Independent**: retrieval `(k, b)` pair with `mutual_knn=true`
- **Dependent**: ARI/F1, graph coverage, runtime, cluster fragmentation
- **Controlled**: channels, calibration settings, fusion settings, preprocessing, seed

## Evaluation

### Metrics

| Metric | Description |
|--------|-------------|
| ARI (`val.ari_selected`) | validation clustering agreement |
| Pairwise F1 | pair-level quality |
| `test_knn_pairs` / `test_local_pairs` | retrieval and local shortlist coverage |
| `graph.mean_degree` | connectivity density |
| #Clusters / #Singletons | fragmentation and over-merge signals |
| Runtime (s) | compute cost |

### Baseline

Implicit reference baseline: `k=300`, `b=300` from `experiments/kaggle-submission-best-b300/config.yaml`.

### Success Criteria

- **Confirm if**: one of the requested settings improves macro ARI with acceptable runtime.
- **Reject if**: quality gains are negligible while runtime/over-merging risk increases.

## Limitations

- High `k,b` combinations are expensive and may require longer queue/runtime.
- Texas lacks validation labels; ARI unavailable there.
