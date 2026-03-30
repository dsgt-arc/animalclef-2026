# Proposal: 001-salamander-aliked-operating-point

**Status**: ready-to-run
**Created**: 2026-03-15
**Author**: Codex

## Objective

- Primary metric: `ARI`
- Target scope: `SalamanderID2025` local matching operating point around the current reviewed winner
- Decision target: whether ALIKED image scale and keypoint budget should change from the current `384 / 1024` default on top of the current best Salamander stack

## Current Setup Status

- This is the materialized `SAL-08` experiment from the backlog.
- The pinned base config now follows the current reviewed Salamander winner from `008` `tta-vflip`, not the older non-TTA draft base.
- Phase A discovery and CV confirmation launchers are ready. Phase B threshold variants are intentionally deferred until Phase A identifies the top settings.

## Hypothesis

The current Salamander winner already depends on a single raw `wt_aliked_lg` channel with `match_ratio`, so ALIKED extraction settings are a likely next lever. Increasing image scale or keypoint budget may improve match recall on difficult pairs, but it may also add noisy correspondences or runtime without improving clustering. If the operating point matters, at least one `local_resize_long_edge` / `local_max_kp` combination should beat the current `384 / 1024` setting on validation `ari_selected`.

## Compare Against

- Competition host baseline: [animalclef-2026-baseline.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/examples/animalclef-2026-baseline.py), which does not include this repo’s square-pad ALIKED stack.
- Workspace baseline: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/001-baseline-megadescriptor/results.md), Salamander `ari_selected=0.1870`.
- Previous best-known for target species/stage: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/008-salamander-squarepad-tta-sweep/results.md), where raw-base `tta-vflip` reached 5-fold mean `ari_selected=0.2821`.
- Working-knowledge entry to confirm or challenge: [working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md) Salamander species row and the TTA/current-best entry.

## Background

The backlog originally framed `SAL-08` on top of `007` body-ratio, but that is no longer the right comparison anchor for this request. The workspace’s current best-reviewed Salamander setting is `008` raw-base `tta-vflip`, so an ALIKED operating-point sweep should start there if the goal is practical improvement rather than historical cleanup.

This experiment therefore changes only two local extraction knobs while preserving the current best-known Salamander stack:

- `local.local_resize_long_edge`
- `local.local_max_kp`

## Method

### Approach

Run a Phase A discovery matrix around the current best config, then confirm the strongest settings with grouped outer-fold CV. Only after Phase A ranking is known should the Phase B `count_thresholds` sweep be materialized.

### Setup

| Component | Details |
|-----------|---------|
| Base config | [config.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/001-salamander-aliked-operating-point/config.yaml) |
| Base anchor | [tta-vflip.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/008-salamander-squarepad-tta-sweep/artifacts/generated_configs/tta-vflip.yaml) |
| Dataset | `SalamanderID2025` only |
| Global branch | `sam3_masked_rgb_square_pad` + MegaDescriptor-L-384 + `tta_vflip=true` |
| Local branch | single raw `wt_aliked_lg` channel, `match_ratio`, no spot/body masking |
| Fusion / clustering | `equal_average` with `rank` normalization, `components` threshold sweep |
| Discovery launcher | [train.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/001-salamander-aliked-operating-point/train.sbatch) |
| CV launcher | [confirm_cv.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/001-salamander-aliked-operating-point/confirm_cv.sbatch) |

### Procedure

1. Materialize Phase A configs for the `4 x 3` `local_resize_long_edge` / `local_max_kp` matrix.
2. Run fold-0 discovery across all Phase A variants.
3. Compare ARI-first discovery outputs and shortlist the strongest settings.
4. Run grouped 5-fold CV only on the shortlisted variants.
5. Materialize Phase B `count_thresholds` variants only after Phase A produces the top 2 settings.

### Phase A Variables

- `local.local_resize_long_edge`: `320`, `384`, `448`, `512`
- `local.local_max_kp`: `768`, `1024`, `1536`

### Phase B Variables

Not materialized yet by design. Apply only to the top 2 Phase A settings:

- `local.count_thresholds`: `[0.25]`, `[0.30]`, `[0.35]`, `[0.40]`

## Evaluation

### Primary Metric

| Metric | Description |
|--------|-------------|
| ARI | competition objective and promotion decision metric |

### Secondary Metrics

| Metric | Description |
|--------|-------------|
| Pairwise F1 | pair-level clustering quality |
| BCubed F1 | cluster assignment quality |
| Cluster profile | `pred_n_clusters`, singleton rate, largest-cluster share |
| Runtime | discovery runtime and pair-benchmark matcher cost for shortlisted variants |

### Success Criteria

- Confirm if: a Phase A setting beats the current `384 / 1024` operating point on ARI
- Strong promotion if: the winning setting survives 5-fold CV and does not materially worsen giant-cluster risk
- Reject if: higher scale or keypoint count adds runtime without improving ARI

### Decision Rule

- Do not update working knowledge from discovery alone.
- Promote only from reviewed CV evidence.
- Keep Phase B threshold tuning conditional on Phase A results; do not brute-force the full combined matrix up front.

## Limitations

- This materialized experiment only automates Phase A. Phase B depends on the ranked Phase A output.
- Pair benchmark review is still required on shortlisted variants because local runtime quality matters here, not just ARI.
