# Proposal: 002-species-specific-k-sweep

**Status**: proposed
**Created**: 2026-03-11
**Author**: evan

## Hypothesis

One retrieval-graph regime is unlikely to maximize ARI across all labeled species:

- `SalamanderID2025` likely needs larger `k` and possibly non-mutual edges to recover same-ID recall.
- `LynxID2025` likely needs smaller `k` and/or reciprocity to suppress bridge edges and giant components.
- `SeaTurtleID2022` should remain the guardrail species because it already behaves relatively well in the current baseline.

## Background

Experiment `001-k-mutual-components-sweep` identifies the best all-dataset control, but the current baseline failure modes already suggest species-specific graph density should be explored before moving deeper into clustering backends.

This experiment isolates each labeled species and sweeps a species-appropriate `k` range with and without reciprocity while keeping the rest of the A0 global-only pipeline fixed.

## Method

### Approach

Run single-dataset graph sweeps for `SalamanderID2025`, `LynxID2025`, and `SeaTurtleID2022`, each with a tailored `k` range.

### Setup

| Component | Details |
|-----------|---------|
| Data | one labeled dataset per config; grouped CV with nested tuning |
| Compute | 1 GPU SLURM array job with 26 tasks |
| Code | `src/animalclef_pipeline/stages/shortlist_stage.py`, `src/animalclef_pipeline/shortlist/`, `src/animalclef_pipeline/cluster/components.py` |
| Configs | `configs/{salamander,lynx,seaturtle}-kXXX-mutual-{on,off}.yaml` |

### Procedure

1. Keep the same raw + MegaDescriptor + global-only + components baseline used in `001`.
2. Run species-specific sweeps:
   - `SalamanderID2025`: `k in {50, 100, 200, 300}`
   - `LynxID2025`: `k in {10, 20, 30, 50, 100}`
   - `SeaTurtleID2022`: `k in {30, 50, 100, 200}`
3. Sweep `mutual_knn in {true, false}` for every setting.
4. Hold `b = k` for current config validity and interpret the sweep strictly as a graph-construction sweep.

### Variables

- **Independent**: species, `retrieval.k`, `retrieval.mutual_knn`
- **Dependent**: `ari_selected`, pairwise F1/recall, cross-identity edge rate, bridge-risk rate, largest-cluster share, singleton rate
- **Controlled**: raw preprocessing, MegaDescriptor global embeddings, no local matching, no calibration, equal-average fusion, connected-components threshold tuning

## Evaluation

### Metrics

| Metric | Description |
|--------|-------------|
| `ari_selected` | primary metric for per-species graph comparison |
| `pairwise_recall` | especially important for Salamander |
| `largest_cluster_share_test` | especially important for Lynx |
| `singleton_rate_test` | especially important for Salamander |
| `cross_identity_edge_rate` | graph purity diagnostic |
| `bridge_risk_rate` | giant-component failure diagnostic |

### Baseline

- Cross-dataset control from `001-k-mutual-components-sweep`
- A0 reference from `experiments/01-baseline/001-baseline-megadescriptor`

### Success Criteria

- Identify one preferred graph regime per labeled species.
- Show whether per-species graph tuning is strong enough to justify species routing later in `10-species-specialized`.
- Produce at least one Salamander setting with better recall/ARI tradeoff than the all-dataset control and at least one Lynx setting with lower giant-component risk.

## Limitations

- This is still a global-only experiment; local evidence is intentionally absent.
- Texas is excluded because there are no local train/val IDs to support grounded per-species selection.
