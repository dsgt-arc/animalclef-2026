# Proposal: 006-k-vs-all-neighbors-sweep

**Status**: proposed
**Created**: 2026-02-22
**Author**: evan

## Hypothesis

For fixed shortlist budget `b`, using `k >= b` should produce essentially the same local shortlist edges as "all-neighbors then top-`b`", because the pipeline computes exact top-`k` per row and then truncates to top-`b`.

Any quality/runtime differences from changing `k` should therefore come primarily from:

1. Retrieval graph connectivity used by clustering (`test_knn_pairs`, graph degree).
2. Calibration candidate pool size before pair sampling.

## Background

The all-dataset pipeline does:

1. Build global top-`k` neighbor lists.
2. Use top-`b` from those lists for expensive local matching.
3. Use the full `k` graph as agglomerative connectivity constraints.

Question to test rigorously:
"Do we need `k` at all, or should we look at all neighbors and only keep `b`?"

This sweep isolates that by varying `k` across:

- `k = b` (minimal graph coverage),
- `k = 200` (current strong default in this repo),
- `k = all` (configured as very large `k`, then clamped to `n-1` in code).

and repeating for two shortlist budgets (`b=50`, `b=100`) across all datasets.

## Method

### Sweep Settings

1. `b050-k050-mutual`
2. `b050-k200-mutual`
3. `b050-kall-mutual`
4. `b100-k100-mutual`
5. `b100-k200-mutual`
6. `b100-kall-mutual`

`kall` is implemented as `k: 1000000`; effective `k` becomes `n-1` in `build_knn_from_similarity`.

### Setup

| Component | Details |
|-----------|---------|
| Data | AnimalCLEF 2026 local metadata, all datasets (`data.datasets: []`) |
| Compute | 1 GPU, 8 CPU cores, 48 GB RAM, SLURM array of 6 jobs |
| Dependencies | `wildlife-tools`, `kornia`, `torch`, `scikit-learn`, `uv` |
| Code | `src/animalclef_pipeline/main.py`, `src/animalclef_pipeline/retrieval.py` |

### Procedure

1. Run all 6 configs via `train.sbatch`.
2. Collect per-run `summary.json`, per-dataset `diagnostics.json`, and logs.
3. Compare per dataset:
   - validation metrics (`ari_selected`, pairwise recall/F1, B-cubed),
   - graph coverage (`pair_counts.test_knn_pairs`, `graph.mean_degree`),
   - local budget usage (`pair_counts.test_local_pairs`),
   - cluster distribution (`#clusters`, `#singletons`),
   - runtime.
4. Check invariance claim:
   - for each fixed `b`, compare `test_local_pairs` between `k=200` and `k=all`.

### Variables

- **Independent**: `retrieval.k` regime (`k=b`, `k=200`, `k=all`) and `retrieval.b` (`50`, `100`)
- **Dependent**: per-dataset ARI, pairwise recall/F1, B-cubed F1, cluster count, singleton count, runtime
- **Controlled**: model stack, channels, fusion method (`powell_linear`), preprocessing (`crop_black` for Lynx), seed, `mutual_knn=true`

## Evaluation

### Metrics

| Metric | Description |
|--------|-------------|
| ARI (`val.ari_selected`) | validation clustering agreement |
| Pairwise recall/F1 | merge coverage and precision balance |
| B-cubed F1 | cluster quality at item level |
| `test_knn_pairs` | retrieval graph density |
| `test_local_pairs` | local-matching compute volume |
| `#clusters`, `#singletons` | over/under-segmentation signal |
| Runtime (s) | compute cost |

### Baseline

- `b050-k200-mutual`
- `b100-k200-mutual`

### Success Criteria

- **Confirm shortlist invariance if**: for fixed `b`, `test_local_pairs` is nearly unchanged between `k=200` and `k=all`.
- **Confirm `k` utility if**: `k=200` or `k=all` improves ARI/recall vs `k=b` with acceptable runtime.
- **Reject need for larger `k` if**: `k=b` matches or exceeds quality with lower cost.

## Limitations

- `k=all` increases graph-set memory and can over-connect agglomerative clustering.
- Dataset-specific behavior may differ (for example Texas has no labeled train split).
- This sweep is single-seed; follow-up should replicate best candidates with additional seeds.

## External References Used For Design

- wildlife-tools `SimilarityPipeline.fit_calibration` all-pairs behavior:
  https://wildlifedatasets.github.io/wildlife-tools/reference_similarity/#similarity.wildfusion.SimilarityPipeline.fit_calibration
- wildlife-tools `WildFusion` shortlisting (`priority_pipeline`, `B`):
  https://wildlifedatasets.github.io/wildlife-tools/reference_similarity/#similarity.wildfusion.WildFusion
- wildlife-tools repository examples:
  https://github.com/WildlifeDatasets/wildlife-tools/tree/main/examples
- Kornia feature docs and matcher recommendations:
  https://kornia.readthedocs.io/en/stable/feature.html
