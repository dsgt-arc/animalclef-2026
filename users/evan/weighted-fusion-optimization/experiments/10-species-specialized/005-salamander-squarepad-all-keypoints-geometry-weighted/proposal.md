# Proposal: 005-salamander-squarepad-all-keypoints-geometry-weighted

**Status**: completed
**Created**: 2026-03-18
**Author**: Codex

## Objective

- Primary metric: `ari_selected`
- Target scope: `SalamanderID2025` only
- Decision target: run a fold-0 discovery test for whether weighted fusion can rescue the square-pad Salamander branch when all keypoint-based wildlife-tools channels, all Kornia keypoint channels, and both spot-geometry channels are enabled together

## User Request This Materializes

Compare Salamander from the workspace baseline using:

- best-reviewed Salamander preprocessing base: `sam3_masked_rgb_square_pad`
- local image size `512` for keypoint extraction
- all wildlife-tools keypoint channels
- all Kornia keypoint channels
- both Salamander spot-geometry channels
- `calibration.method=platt`
- `clustering.method=agglo`
- `powell_linear` plus a stronger random-simplex weight search to check whether broader optimization finds better weights

## Compare Against

- Competition host baseline: `examples/animalclef-2026-baseline.py`
- Workspace baseline: `experiments/01-baseline/001-baseline-megadescriptor` Salamander `ari_selected=0.1870`
- Best reviewed Salamander global preprocessing control: `experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation` `sam3_masked_rgb_square_pad` fold-0 `ari_selected=0.2752`
- Best reviewed square-pad local anchor: `experiments/05-local-matching/001-salamander-aliked-operating-point` `le448-kp1536` grouped 5-fold mean `ari_selected=0.3141`
- Current overall reviewed Salamander leader: `experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision` raw core-4 `matches + platt + powell_linear`, grouped 5-fold mean `ari_selected=0.4586`

## Background

Two reviewed negative results define why this exact follow-up is warranted:

1. `experiments/07-fusion/003-salamander-a0-all-matchers-platt` showed that raw-A0 all-channel fusion with `equal_average` regresses to grouped 5-fold mean `ari_selected=0.3490`.
2. `experiments/10-species-specialized/002-salamander-raw-plus-spot-geometry` showed that square-pad `raw + geometry` under uncalibrated `equal_average` is strongly negative on fold `0`.

Those runs say broad Salamander channel sets should not be averaged naively. They do not answer the weighted version of the question, which is what this experiment targets.

The current single-channel square-pad operating-point work also matters:

- `experiments/05-local-matching/001-salamander-aliked-operating-point` found `448 / 1536` best on the reviewed single-channel ALIKED branch.
- This experiment intentionally overrides that local image-size conclusion because the user explicitly requested `local_resize_long_edge=512`.

## Method

### Approach

Freeze the Salamander square-pad branch, widen the local stack to all keypoint-based channels plus both geometry channels, and compare three linear-fusion optimizers:

1. `powell_linear` control
2. `random_dirichlet` default coverage
3. `random_dirichlet` high-budget sparse search

### Setup

| Component | Details |
|-----------|---------|
| Data | `SalamanderID2025`, outer fold `0 / 5`, nested tuning enabled |
| Global branch | `sam3_masked_rgb_square_pad` + MegaDescriptor-L-384 + `tta_vflip=true` |
| Retrieval | mutual shortlist `k=300`, `b=300` |
| Wildlife local channels | `wt_superpoint_lg`, `wt_aliked_lg`, `wt_disk_lg`, `wt_sift_lg` |
| Kornia local channels | `kornia_keynet_adalam`, `kornia_keynet_smnn`, `kornia_disk_adalam`, `kornia_disk_smnn`, `kornia_disk_lg` |
| Geometry channels | `spot_constellation`, `spot_delaunay` |
| Local image size | `512` |
| Wildlife keypoint cap | `1536` |
| Score route | `local.match_score_mode=matches` |
| Calibration | `platt` |
| Clustering | `agglo` only |
| Fusion | linear weighted fusion with optimizer variants |

### Variants

| Variant | Purpose | Key overrides |
|---------|---------|---------------|
| `agglo-powell-control` | direct requested `powell_linear` route | `fusion.optimizer=powell` |
| `agglo-random-dirichlet-default` | broader simplex search without changing regularization | `fusion.optimizer=random_dirichlet`, `random_search_samples=128` |
| `agglo-random-dirichlet-1024-sparse` | high-budget weight search with weaker anti-sparsity bias | `fusion.optimizer=random_dirichlet`, `random_search_samples=1024`, `weight_floor=0.0`, `entropy_reg=0.0` |

## Evaluation

### Primary Metric

| Metric | Description |
|--------|-------------|
| ARI | competition objective and promotion gate |

### Secondary Metrics

| Metric | Description |
|--------|-------------|
| Pairwise F1 | pair-level cluster quality |
| BCubed F1 | cluster assignment quality |
| Cluster profile | `n_clusters`, singleton rate, largest-cluster share |
| Runtime | cost of all-channel weighted fusion plus spot-artifact generation |
| Selected weights | whether the optimizer actually suppresses weak channels instead of diluting the stack |

### Success Criteria

- Minimum success: beat the stronger reviewed square-pad fold-0 control family rather than collapsing below the older geometry and equal-average negatives
- Strong success: beat the raw all-channel equal-average negative control `0.3490` on the same fold-0 protocol family
- Promotion-level success: justify a later grouped-CV confirmation run against the current overall reviewed Salamander leader `0.4586`

### Decision Rule

- Treat this pack as fold-0 discovery only.
- Promote nothing into working knowledge from these runs alone.
- If one variant is clearly strongest, use it as the candidate for a later grouped-CV confirmation run.

## Limitations

- This is a combined challenger, not a clean one-variable ablation.
- `local_resize_long_edge=512` is user-requested and not the current single-channel operating-point winner.
- Negative results may still be informative if the learned weights show that geometry and weaker channels are consistently driven toward near-zero weight.
