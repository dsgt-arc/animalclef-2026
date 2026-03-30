# Proposal: 009-salamander-squarepad-body-tta-sweep

**Status**: ready-to-run
**Created**: 2026-03-15
**Author**: Codex

## Objective

- Primary metric: `ARI`
- Target scope: `SalamanderID2025` preprocessing plus TTA on the confirmed `007` non-TTA winner
- Decision target: whether body-base TTA should replace raw-base `008` `tta-vflip` as the Salamander default, or whether the body-ratio branch remains only the correct no-TTA control

## Current Setup Status

- `SAL-02` from [docs/experiments/backlog.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/experiments/backlog.md) is now materialized here.
- The pinned base config mirrors [squarepad-body-aliked-ratio.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/007-salamander-squarepad-local-ari-search/configs/squarepad-body-aliked-ratio.yaml) from `007`.
- Discovery and 5-fold CV launchers are ready; the next action is running the sweep, not more setup work.

## Hypothesis

`007` showed that the stronger non-TTA Salamander control is body-masked `wt_aliked_lg` with `match_ratio`, not the earlier raw-ratio discovery branch. `008` then showed that global `tta-vflip` substantially helps the weaker raw-ratio branch. If TTA and body masking are complementary rather than competing explanations for the gain, the body-ratio base should also improve under `tta-vflip` and may exceed the current raw-base `tta-vflip` winner on mean ARI.

## Compare Against

- Competition host baseline: [examples/animalclef-2026-baseline.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/examples/animalclef-2026-baseline.py), which uses MegaDescriptor and DBSCAN for `SalamanderID2025` without this repo's later square-pad local stack.
- Workspace baseline: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/001-baseline-megadescriptor/results.md), which reports Salamander `ari_selected=0.1870`.
- Previous best-known relevant stage: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/008-salamander-squarepad-tta-sweep/results.md), where raw-base `tta-vflip` reached 5-fold mean `ari_selected=0.2821`.
- Non-TTA control to preserve: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/007-salamander-squarepad-local-ari-search/results.md), where `squarepad-body-aliked-ratio` reached 5-fold mean `ari_selected=0.2459`.
- Working-knowledge entry to confirm or challenge: [working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md) Salamander row plus the non-TTA and TTA entries.

## Background

The backlog already identified this as the cleanest next Salamander follow-up after `007` and `008`:

- `007` corrected the no-TTA default from raw ratio to body ratio.
- `008` validated `tta-vflip` on the raw branch, but did not test the stronger body-base control.

That leaves one obvious unresolved question: does TTA help because the raw branch happened to benefit from flip invariance, or because the Salamander stack in general benefits from TTA once square-pad preprocessing and local matching are in place?

## Method

### Approach

Keep the `007` body-ratio stack fixed and change only the global TTA policy.

### Setup

| Component | Details |
|-----------|---------|
| Data | `SalamanderID2025`, `identity_group_kfold`, nested tuning enabled |
| Base config | [config.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/009-salamander-squarepad-body-tta-sweep/config.yaml) |
| Global branch | MegaDescriptor-L-384, `sam3_masked_rgb_square_pad`, `tta_*` varied |
| Local branch | single `wt_aliked_lg`, `match_ratio`, body-local mask enabled via `salamander_spot.local_mask_mode=body` |
| Fusion / clustering | `equal_average` + `rank` local normalization, `components` threshold sweep up to `0.96` |
| Launchers | [train.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/009-salamander-squarepad-body-tta-sweep/train.sbatch), [confirm_cv.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/009-salamander-squarepad-body-tta-sweep/confirm_cv.sbatch) |

### Procedure

1. Materialize per-variant configs from the pinned body-ratio base YAML.
2. Run fold-0 discovery on `tta-off`, `tta-vflip`, and `tta-hflip`.
3. Compare discovery outputs with the aggregate report under `artifacts/comparison_tta_variants.{json,md}`.
4. Run 5-fold confirmation across the same three variants with `confirm_cv.sbatch`.
5. Compare mean ARI against both body `tta-off` and the reviewed raw-base `008` `tta-vflip` winner.

### Variants

- `tta-off`: the exact `007` body-ratio base without flips
- `tta-vflip`: highest-priority challenger because it won `008` on the raw branch
- `tta-hflip`: cheaper alternative challenger retained from `008`

Intentionally excluded:

- `tta-hflip-vflip`, because raw-base discovery already lost with that policy in `008` and the backlog explicitly prioritized the lower-cost three-variant sweep instead

## Evaluation

### Primary Metric

| Metric | Description |
|--------|-------------|
| ARI | primary promotion decision metric |

### Secondary Metrics

| Metric | Description |
|--------|-------------|
| Pairwise F1 | pair-level clustering quality |
| BCubed F1 | assignment quality with singleton sensitivity |
| Runtime | cost multiplier relative to body `tta-off` |
| Cluster profile | number of clusters, singleton rate, and largest-cluster share |

### Success Criteria

- Confirm if: body `tta-vflip` or body `tta-hflip` beats body `tta-off` on mean `ari_selected`
- Strong promotion if: the winning body-base TTA variant also beats or meaningfully challenges raw-base `008` `tta-vflip` at `0.2821`
- Reject if: TTA raises runtime but does not improve mean ARI over the body `tta-off` control

### Decision Rule

- Update working knowledge only if a reviewed 5-fold body-base TTA variant becomes the new Salamander current best-known setting.
- If body-base TTA helps vs the no-TTA control but still loses to raw-base `tta-vflip`, keep the result as supported context rather than replacing the default.

## Limitations

- The discovery sweep is still fold `0` only; promotion depends on the 5-fold confirmation bundle.
- This experiment does not answer whether alpha tuning, retrieval changes, or backend changes would outperform either TTA branch.
