# Proposal: 006-salamander-squarepad-all-keypoints-b050-followup

**Status**: in-progress
**Created**: 2026-03-19
**Author**: Codex

## Objective

- Primary metric: `ari_selected`
- Target scope: `SalamanderID2025` only
- Decision target: decide whether the `SAL-27` weighted square-pad branch still looks competitive under a fast `b=50` scout once the agglo threshold ceiling is removed and the suspicious geometry weight is ablated

## Hypothesis

The `SAL-27` branch should retain some of its fold-0 advantage when the expensive local shortlist is reduced to `b=50`, as long as the retrieval graph remains dense enough for clustering and the agglo threshold search is expanded above `0.45`. If the large `spot_constellation` weight was mostly acting as conservative score shaping, then either removing `spot_constellation` or removing geometry entirely should hold or improve ARI once the threshold ceiling is removed.

## Compare Against

- Competition host baseline: [animalclef-2026-baseline.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/examples/animalclef-2026-baseline.py)
- Workspace baseline: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/001-baseline-megadescriptor/results.md), Salamander `ari_selected=0.1870`
- Previous best-known for target species/stage: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision/results.md), grouped 5-fold mean `ari_selected=0.4586`
- Immediate parent branch: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/005-salamander-squarepad-all-keypoints-geometry-weighted/results.md), fold-0 `ari_selected=0.6145` with threshold-ceiling and geometry-weight caveats
- Working-knowledge entry to confirm or challenge: [working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md) Salamander current-best and local-shortlist-density entries

## Background

`SAL-27` produced the strongest fold-0 Salamander score seen on this square-pad branch, but two review findings block immediate confirmation work:

1. all three reviewed variants selected the maximum searched agglo threshold `0.45`
2. `spot_constellation` got the largest learned weight even though post-hoc probing showed it was nearly non-discriminative by itself and its saved Platt calibrator had a negative slope

This follow-up is intentionally narrower and faster. It keeps the weighted square-pad branch, drops the expensive local shortlist to `b=50`, expands the agglo threshold grid, and asks the geometry question directly with focused ablations.

External priors also support this direction. The official AnimalCLEF 2026 task page is clustering with ARI, the 2025 overview says global-local fusion plus calibration is the public baseline, the 2025 winner reports `B=50`, and the 2025 runner-up shows that calibrated fusion and species-specific thresholds still matter. See [2026-03-19-sal29-b050-followup-priors.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/deep-research/2026-03-19-sal29-b050-followup-priors.md).

## Method

### Approach

Port the best `SAL-27` config into a fast scout regime by keeping retrieval dense for graph construction (`k=300`) while shrinking only the expensive local shortlist (`b=50`). Expand the agglo threshold grid above `0.45`, reduce calibration to a still-diverse subset, and compare the full stack against two geometry ablations.

### Setup

| Component | Details |
|-----------|---------|
| Data | `SalamanderID2025`, outer fold `0 / 5`, nested tuning enabled |
| Global branch | `sam3_masked_rgb_square_pad` + MegaDescriptor-L-384 + `tta_vflip=true` |
| Retrieval | dense graph `k=300`, fast local shortlist `b=50`, `mutual_knn=true` |
| Local branch | all wildlife-tools keypoint channels + all Kornia keypoint channels |
| Geometry branch | full stack or targeted ablation depending on config |
| Calibration | `platt`, `calib_max_total=300`, `calib_max_per_id=4`, `min_pairs_per_channel=100` |
| Clustering | `agglo` only with expanded threshold grid up to `0.70` |
| Compute | 1 GPU per fold-0 run, same single-run runner as `SAL-27`, materially cheaper local matching due to `b=50` |
| Code | `src/animalclef_pipeline/dataset_fit.py`, `src/animalclef_pipeline/dataset_predict.py`, `src/animalclef_pipeline/fusion/weighted_sum.py`, `src/animalclef_pipeline/cluster/agglo.py` |

### Procedure

1. Run the fast `k=300, b=50` control that keeps the full `SAL-27` channel stack.
2. Run `spot_constellation` and full-geometry ablations under the same fast regime.
3. Review ARI first, then selected agglo thresholds, runtime, and whether geometry still helps once the threshold search is no longer clipped.

### Variables

- **Independent**: geometry channel set, local shortlist budget `b`, calibration cap, agglo threshold grid
- **Dependent**: `ari_selected`, Pairwise F1, BCubed F1, chosen agglo threshold, runtime, local pair counts
- **Controlled**: dataset, preprocessing, local image size `512`, fusion optimizer `random_dirichlet` with `1024` samples, seed, outer fold

## Evaluation

### Primary Metric

| Metric | Description |
|--------|-------------|
| ARI | competition objective and direct promotion gate |

### Secondary Metrics

| Metric | Description |
|--------|-------------|
| Pairwise F1 | precision/recall tradeoff in the induced partition |
| BCubed F1 | cluster-assignment quality |
| Selected agglo threshold | whether the expanded grid resolves the `0.45` ceiling |
| Runtime and pair counts | how much the `b=50` scout actually saves |
| Geometry ablation deltas | whether the suspicious geometry weight was helping, neutral, or harmful |

### Baseline

- `SAL-27` full-budget parent: fold-0 `ari_selected=0.6145`
- Current reviewed Salamander grouped-CV leader: `0.4586`
- Raw-A0 `B=50` historical single-channel reference: fold-0 `0.2266`

### Success Criteria

- **Confirm if**: at least one `b=50` variant remains clearly competitive with the parent branch while no longer clipping at the old `0.45` threshold ceiling
- **Strong signal if**: one of the geometry ablations matches or beats the full stack, making the follow-up branch simpler and more trustworthy
- **Reject if**: all `b=50` variants collapse relative to the parent branch or the threshold search still lands on the new grid ceiling without clarifying the geometry issue

### Decision Rule

- Promote only one fast-scout winner.
- Do not move any geometry-heavy story into working knowledge from this pack alone.
- If a winner emerges, use that single config for the later grouped-CV confirmation run.

## Limitations

- This is still fold-0 discovery only.
- Lowering `b` changes both compute cost and local evidence supply, so a weaker result may reflect the fast-scout regime rather than a fundamental branch failure.
- The external 2025 winner priors come from open-set identification, not the exact clustering pipeline used here, so they are design priors rather than direct metric promises.
