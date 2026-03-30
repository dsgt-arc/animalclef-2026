# Proposal: 002b-species-specific-k-b-sweep

**Status**: proposed
**Created**: 2026-03-12
**Author**: evan

## Hypothesis

Once local matching is enabled, the best shortlist budget `b` may no longer sit at `b = k`, and the best retrieval depth `k` may shift by species. A joint `k,b` sweep should therefore outperform the graph-only `002` carry-forward, especially on species where higher `k` only helped recall once there was a second-stage local rescoring budget to spend.

## Background

Experiment `002-species-specific-k-sweep` identified the best graph-only retrieval regime per labeled species, but it intentionally held `b = k` and disabled local matching. That answered the retrieval-graph question, not the shortlist-budget question.

This follow-up keeps the best species routing from `002`, turns on a fixed light local stack, and jointly sweeps `retrieval.k` with `retrieval.b` up to `300`.

## Method

### Approach

Run one labeled species per config, fix `mutual_knn` to the best `002` setting for that species, and sweep `k` with `b <= k` under a shared local-matching stack.

### Setup

| Component | Details |
|-----------|---------|
| Data | one labeled dataset per config; grouped CV with nested tuning |
| Compute | 1 GPU SLURM array job with 25 tasks |
| Base routing from `002` | Lynx `mutual_knn=true`; Salamander `mutual_knn=false`; SeaTurtle `mutual_knn=false` |
| Local stack | `wt_aliked_lg` + `kornia_keynet_adalam`, no calibration, equal-average fusion with rank normalization |
| Clustering | connected components with expanded threshold grid |
| Config generation | `scripts/generate_configs.py` writes `configs/*.yaml` deterministically |

### Procedure

1. Start from the species-specific winners from `002` instead of the old shared control.
2. Keep preprocessing and global embeddings fixed to the `002` raw MegaDescriptor setup.
3. Enable local matching with a light two-channel stack:
   - `wildlife_tools_channels: ["wt_aliked_lg"]`
   - `kornia_channels: ["kornia_keynet_adalam"]`
4. Hold `mutual_knn` fixed by species:
   - `LynxID2025`: `true`
   - `SalamanderID2025`: `false`
   - `SeaTurtleID2022`: `false`
5. Sweep `k` and `b` jointly with `b <= k`, but trim the matrix to a coarse first-pass budget that still reaches `300`:
   - for each `k`, test `b in {10, 50, k}` after dropping duplicates and invalid `b > k`
   - `LynxID2025`: `k in {10, 30, 100, 300}`
   - `SalamanderID2025`: `k in {50, 100, 300}`
   - `SeaTurtleID2022`: `k in {30, 100, 300}`
6. Compare the resulting ARI surface and shortlist pair counts to determine whether higher `k` only becomes useful once `b` is decoupled from it.

### Variables

- **Independent**: species, `retrieval.k`, `retrieval.b`
- **Dependent**: `ari_selected`, pairwise F1/recall, shortlist pair counts, local pair counts, cross-identity edge rate, bridge-risk rate
- **Controlled**: raw preprocessing, MegaDescriptor global embeddings, fixed local matcher stack, no calibration, equal-average fusion, connected-components clustering

## Evaluation

### Metrics

| Metric | Description |
|--------|-------------|
| `ari_selected` | primary metric for selecting `(k, b)` per species |
| `pairwise_f1` | clustering quality diagnostic |
| `pairwise_recall` | checks whether larger `k` recovers same-ID neighbors |
| `pair_counts.val_knn_pairs` | graph density diagnostic |
| `pair_counts.val_local_pairs` | actual local budget spent after shortlist pruning |
| `cross_identity_edge_rate` | graph purity diagnostic |
| `bridge_risk_rate` | giant-component failure diagnostic |

### Success Criteria

- Identify one preferred `(k, b)` setting per labeled species.
- Confirm whether any species benefits from higher `k` only when `b` is allowed to grow independently.
- Produce a shortlist budget recommendation that can be carried into later local-fusion experiments.

## Limitations

- This still holds the local matcher stack fixed; it does not tune local channels, gating, calibration, or fusion weights.
- Texas remains out of scope because it does not support grounded per-species model selection on local train/val identities.
