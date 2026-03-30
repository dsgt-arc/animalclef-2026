# Proposal: 001-k-mutual-components-sweep

**Status**: proposed
**Created**: 2026-03-11
**Author**: evan

## Hypothesis

The current A0 MegaDescriptor baseline is losing ARI primarily through graph-shape errors, not through preprocessing or local matching. Lower `k` and/or stricter reciprocity should reduce bridge edges and giant components for `LynxID2025` and `TexasHornedLizards`, while higher `k` without reciprocity may recover same-ID connectivity for `SalamanderID2025`.

## Background

Current baseline behavior is polarized:

- `LynxID2025` collapses into a giant component on test.
- `SalamanderID2025` is heavily over-fragmented.
- `SeaTurtleID2022` is the most stable labeled guardrail.
- `TexasHornedLizards` has no local labels, so it is diagnostic only.

This makes `retrieval.k` and `retrieval.mutual_knn` the cheapest high-signal variables to sweep before changing clustering backends or adding code.

## Method

### Approach

Run an 8-way global-only graph sweep using the existing MegaDescriptor A0 baseline, changing only:

1. `retrieval.k`
2. `retrieval.mutual_knn`

Keep connected-components clustering and threshold tuning unchanged so the experiment isolates graph construction.

### Setup

| Component | Details |
|-----------|---------|
| Data | `LynxID2025`, `SalamanderID2025`, `SeaTurtleID2022`, `TexasHornedLizards`; grouped CV with nested tuning |
| Compute | 1 GPU SLURM array job with 8 tasks |
| Code | `src/animalclef_pipeline/stages/shortlist_stage.py`, `src/animalclef_pipeline/shortlist/`, `src/animalclef_pipeline/cluster/components.py` |
| Configs | `configs/k020-mutual-{on,off}.yaml`, `configs/k050-mutual-{on,off}.yaml`, `configs/k100-mutual-{on,off}.yaml`, `configs/k200-mutual-{on,off}.yaml` |

### Procedure

1. Reuse the A0 MegaDescriptor baseline with raw preprocessing and no local matching.
2. Sweep `k in {20, 50, 100, 200}` and `mutual_knn in {true, false}`.
3. Hold `retrieval.b = retrieval.k` only for config validity; do not interpret `b` as a tuned variable in this experiment.
4. Compare validation ARI, pairwise metrics, and graph diagnostics against cluster profile shifts on test.

### Variables

- **Independent**: `retrieval.k`, `retrieval.mutual_knn`
- **Dependent**: `ari_selected`, pairwise F1/recall, cross-identity edge rate, bridge-risk rate, largest-cluster share, singleton rate
- **Controlled**: raw preprocessing, MegaDescriptor global embeddings, no local matching, no calibration, equal-average fusion, connected-components threshold tuning

## Evaluation

### Metrics

| Metric | Description |
|--------|-------------|
| `ari_selected` | primary clustering metric on labeled validation datasets |
| `pairwise_f1` | pairwise clustering quality |
| `cross_identity_edge_rate` | fraction of validation graph edges connecting different IDs |
| `bridge_risk_rate` | diagnostic for likely giant-component bridge edges |
| `largest_cluster_share_test` | giant-component collapse diagnostic |
| `singleton_rate_test` | fragmentation diagnostic |

### Baseline

Reference: `experiments/01-baseline/001-baseline-megadescriptor`

Known failure pattern:

- `LynxID2025`: dominant giant component
- `SalamanderID2025`: extreme singleton fragmentation
- `SeaTurtleID2022`: strongest current labeled baseline
- `TexasHornedLizards`: shadow diagnostic only

### Success Criteria

- At least one setting improves weighted validation `ari_selected` over the current A0 baseline.
- At least one setting materially reduces `LynxID2025` largest-cluster share without destroying `SeaTurtleID2022`.
- At least one setting materially reduces `SalamanderID2025` singleton rate or improves its validation pairwise recall.

## Limitations

- `TexasHornedLizards` has no local train/val IDs and should not drive graph selection.
- Because the current config requires `b <= k`, this sweep sets `b = k`; `b` is not being optimized here.
