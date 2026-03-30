# Proposal: 001-salamander-aliked-b050-backend-sweep

**Status**: materialized
**Created**: 2026-03-19
**Author**: Codex

## Objective

- Primary metric: `ari_selected`
- Target scope: `SalamanderID2025` only
- Decision target: decide whether the current fixed single-channel `wt_aliked_lg` `k=300, b=50` Salamander route should use `agglo`, `hdbscan`, or `components` as its default clustering backend

## User Request This Materializes

Create a rigorous backend comparison that isolates the clustering decision on a smaller local shortlist using one matcher only:

- `wt_aliked_lg`
- smaller local budget `b=50`
- compare `HAC` (`agglo`) against `HDBSCAN`
- keep the experiment controlled enough that the winner is hard to argue with

## Compare Against

- Competition host baseline: `examples/animalclef-2026-baseline.py`
- Workspace baseline: `experiments/01-baseline/001-baseline-megadescriptor` Salamander `ari_selected=0.1870`
- Relevant Salamander single-channel reference: `experiments/05-local-matching/001-salamander-aliked-operating-point` best reviewed grouped-CV `le448-kp1536` mean `ari_selected=0.3141`
- Current overall reviewed Salamander leader: `experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision` grouped mean `ari_selected=0.4586`

## Hypothesis

On a controlled square-pad Salamander route with one calibrated local matcher and `k=300, b=50`, backend choice should still matter. `agglo` may remain strongest because it respects the retrieval connectivity graph and tends to make conservative merges, but `hdbscan` is a real challenger because it can adapt to uneven local density. `components` should remain in the pack as the cheapest graph-threshold sanity baseline.

## Method

### Core design rule

Freeze everything except the clustering backend.

This pack is intentionally **backend-only**:

- same preprocessing
- same global model
- same retrieval graph
- same local matcher
- same score route
- same calibration
- same fusion rule
- same outer folds

That means the fused matrix is held fixed across configs and only the graph-to-cluster conversion changes.

### Setup

| Component | Fixed choice |
|-----------|--------------|
| Data | `SalamanderID2025`, grouped 5-fold CV, nested tuning enabled |
| Preprocessing | `sam3_masked_rgb_square_pad` |
| Global branch | MegaDescriptor-L-384 with `tta_vflip=true` |
| Retrieval | `k=300`, `b=50`, `mutual_knn=true` |
| Local branch | single wildlife-tools channel `wt_aliked_lg` only |
| Local operating point | `local_resize_long_edge=448`, `local_max_kp=1536` |
| Score route | `local.match_score_mode=matches` |
| Calibration | `platt` |
| Fusion | backend-neutral `equal_average` with fixed `alpha=0.50` |
| Seed | `42` |

### Why the fusion is fixed

If `fusion.method=linear` were allowed here, the optimizer would tune weights or alpha against each backend separately. That would answer a different question: "which full end-to-end route wins after backend-specific retuning?" The purpose of this pack is narrower and cleaner: "given the same fused scores, which clustering backend behaves best?"

### Variants

| Variant | Purpose |
|---------|---------|
| `components-k300-b050-aliked-platt` | graph-threshold baseline on the fixed fused matrix |
| `agglo-k300-b050-aliked-platt` | direct `HAC` comparison on the same fused matrix |
| `hdbscan-k300-b050-aliked-platt` | density-based challenger on the same fused matrix |

## Evaluation

### Primary metric

| Metric | Why it matters |
|--------|----------------|
| `ari_selected` | competition objective and the selection metric that decides the winner |

### Secondary metrics

| Metric | Why it matters |
|--------|----------------|
| Pairwise F1 | checks whether the backend is over-merging or over-splitting |
| BCubed F1 | assignment quality beyond pair recall |
| Predicted cluster count | catches fragmentation or giant-component collapse |
| Singleton rate | especially important for `hdbscan` because noise is relabeled to singleton clusters |
| Largest cluster share | detects merge explosions |
| Selected threshold / HDBSCAN params | shows whether the tuning grid is clipped or unstable |

## Success Criteria

- Minimum success: one backend wins on grouped 5-fold mean `ari_selected`
- Stronger success: the winner also takes most folds and does not rely on boundary-limited parameter selection
- Promotion-level success: the winning backend beats the main controls by a clear enough margin to become the default clustering choice for this exact `k=300, b=50, wt_aliked_lg, platt` route

## Decision Rule

- Prefer mean `ari_selected` first
- If means are effectively tied, prefer the backend with better fold stability and fewer cluster-pathology warnings
- Do not promote a winner if its best parameter is obviously clipped at the edge of the search grid
- If the result is close or contradictory, the next step is a second pack that allows backend-specific fusion retuning; do not blur that question into this pack

## Limitations

- This answers the backend question only for the fixed single-channel `wt_aliked_lg` `b=50` Salamander route
- `hdbscan` here is not graph-constrained the way `agglo` is, so this is a fair end-to-end route comparison, not a literal "same graph, different algorithm" test
- A later winner from this pack still needs to prove itself against stronger multi-channel Salamander routes before it changes species-wide defaults
