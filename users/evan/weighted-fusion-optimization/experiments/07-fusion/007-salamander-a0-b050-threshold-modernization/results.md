# Results: 007-salamander-a0-b050-threshold-modernization

**Status**: `valid`
**Date Completed**: 2026-03-19
**Author**: Codex
**Decision Impact**: `route_surface review now closes SAL-28 as a negative branch; stop budget/core4/learned follow-ons unless a stronger B50 candidate graph is first re-established`

## Summary

Grouped-CV `route_surface` review completed on `2026-03-19`:

- all six reviewed `route_surface` variants stayed effectively at zero ARI
- best reviewed route was `007-sal28-route-multi-soft-ratio-platt-components` at mean Salamander `ari_selected=0.0059`
- `007-sal28-route-s030-ratio-platt-components` and `007-sal28-route-multi-ratio-platt-components` tied at `0.0030`
- `007-sal28-route-s030-matches-platt-components`, `007-sal28-route-multi-matches-platt-components`, and `007-sal28-route-multi-soft-matches-platt-components` tied at `0.000643`
- the `multi_soft` challenger did materialize and fit the extra calibrators (`sum_confidence`, `mean_confidence`), but it never became competitive with the historical Salamander B50 control, let alone the reviewed `k300_b300` multichannel winner
- fold-`0` diagnostics show this route pack entered clustering from a much weaker candidate graph than the earlier B50 control: `4209` test pairs, mean degree `12.2`, and `190` isolated nodes here versus `9029`, `26.2`, and `4` in the earlier `003-salamander-a0-wt-aliked-lg-k050-b050` control
- the generic `_status/review_bundle.json` marks these cross-val runs as `missing_summary`, but that is a review-hook mismatch: these runs correctly write `cv_summary.json`, not `summary.json`

## Compare Against

- Competition host baseline: [animalclef-2026-baseline.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/examples/animalclef-2026-baseline.py)
- Workspace baseline: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/001-baseline-megadescriptor/results.md)
- Previous best-known for target branch: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision/results.md)

## Key Metrics

### Primary Metric

| Scope | ARI | Delta vs main compare target | Notes |
|------|-----|-------------------------------|-------|
| `multi-soft-ratio-platt` | `0.0059` | `-0.2207` vs branch-local `0.2266` | best reviewed route, still decisively non-competitive |
| `s030-ratio-platt` | `0.0030` | `-0.2236` vs branch-local `0.2266` | tied with `multi-ratio-platt`; slight separation from the `matches` family only |
| `multi-ratio-platt` | `0.0030` | `-0.2236` vs branch-local `0.2266` | threshold ladder did not improve over single-threshold ratio |
| `s030-matches-platt` | `0.000643` | `-0.2260` vs branch-local `0.2266` | highly singleton-heavy |
| `multi-matches-platt` | `0.000643` | `-0.2260` vs branch-local `0.2266` | identical CV result to `s030-matches-platt` |
| `multi-soft-matches-platt` | `0.000643` | `-0.2260` vs branch-local `0.2266` | extra soft-confidence channels did not improve clustering |

### Secondary Metrics

| Scope | Pairwise F1 | BCubed F1 | Other | Notes |
|------|-------------|-----------|-------|-------|
| `multi-soft-ratio-platt` | `0.0618` | `0.3326` | `33.2` mean clusters, `0.860` singleton rate | best reviewed route, but still badly fragmented |
| `s030-ratio-platt` / `multi-ratio-platt` | `0.0765` | `0.2998` | `20.8` mean clusters, `0.837` singleton rate | ratio family separated slightly from the `matches` family without becoming usable |
| `s030-matches-platt` / `multi-matches-platt` / `multi-soft-matches-platt` | `0.0456` | `0.3864` | `41.0` mean clusters, `0.955` singleton rate | same clustered outcome across all three `matches` routes |

## Reproducibility

| Field | Value |
|------|-------|
| Config path | [generated_configs/](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/007-salamander-a0-b050-threshold-modernization/artifacts/launches/route_surface/generated_configs/) |
| Output dir | [route_surface/](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/007-salamander-a0-b050-threshold-modernization/artifacts/cross_val/route_surface/) |
| Registry path | per-run [experiment_registry.jsonl](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/007-salamander-a0-b050-threshold-modernization/artifacts/cross_val/route_surface/007-sal28-route-s030-ratio-platt-components/experiment_registry.jsonl) and peers |
| Job ID(s) | launchers `28470`, `28479`; child runs `28471`, `28472`, `28473`, `28474`, `28480`, `28481` |
| Dataset scope | `SalamanderID2025` |
| Split strategy / fold | grouped 5-fold CV |
| Seed | `42` |
| Runtime | `15.1` to `18.7` minutes per grouped-CV job |

## Artifact Validity Checks

- Log health: scheduler exit clean on all six reviewed child jobs (`ExitCode 0:0`)
- Partial-dataset caveat: no
- Submission / summary integrity: `cv_summary.json` and fold-level `summary.json` exist; cross-val pack does not emit top-level `summary.json`
- Reused outputs or stale artifacts: none seen in the reviewed batch
- Status contract integrity: generic `_status/review_bundle.json` falsely reports `missing_summary` because it expects `summary.json` instead of `cv_summary.json`
- Trust level: medium-high for route review; the full reviewed route subset is complete and coherent, but later pack phases were intentionally not launched after the negative route result

## Pipeline QA

- Config/registry consistency: generated configs, run dirs, and launcher manifests align for all reviewed routes
- Evaluation protocol issues: no dataset-scope mismatch; this is a full grouped-CV Salamander review for the launched route subset
- Implementation concerns:
  - the three `matches`-based routes landed on identical grouped-CV outcomes despite materially different channel families
  - the fold-`0` route graph is far weaker than the earlier B50 control on the same nominal `k=50`, `b=50` branch, so this experiment does not isolate threshold-family effects as cleanly as intended
- Error summary: no runtime errors, but the generic cross-val review hook needs a `cv_summary.json` aware path to avoid false `missing_summary` signals

## Analysis

Current evidence is decisively negative.

### 1. The threshold family was not the main bottleneck

- The `multi` and `multi_soft` routes never turned the branch into a competitive one.
- In the `matches` family, adding a threshold ladder and then adding `sum_confidence` / `mean_confidence` changed nothing at grouped-CV level.
- In the `match_ratio` family, richer routes separated slightly, but the best result was still only `0.0059` ARI.

### 2. The candidate graph was already too weak for route modernization to matter

- The fold-`0` `SAL-28` route pack enters clustering with `4209` test pairs, mean degree `12.2`, and `190` isolated nodes.
- The earlier B50 branch-local control at [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/003-salamander-a0-local-budget-bootstrap/results.md) entered with `9029` test pairs, mean degree `26.2`, and only `4` isolated nodes.
- That gap is large enough that the route comparison is no longer answering only the threshold question. The branch was already operating in a much weaker candidate regime than the intended reference.

### 3. Literature supports moving this question to a stronger preprocessing and retrieval branch

- The top 2025 AnimalCLEF systems and broader patterned-animal re-identification papers consistently use coarse-to-fine retrieval, segmentation or targeted cropping, then local verification and fusion rather than expecting a threshold ladder on one matcher to rescue a weak shortlist.
- A literature-backed synthesis is recorded in [2026-03-19-sal28-b50-matching-collapse-literature.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/deep-research/2026-03-19-sal28-b50-matching-collapse-literature.md).

## Knowledge Update

- Working-knowledge change required: no
- If yes: n/a
- If no: this is a reviewed negative route result, not a new best-known setting

## Artifacts

| Type | Location |
|------|----------|
| Config(s) | [configs/](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/007-salamander-a0-b050-threshold-modernization/configs/) |
| Status bundle | per-run [_status/](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/007-salamander-a0-b050-threshold-modernization/artifacts/cross_val/route_surface/007-sal28-route-s030-ratio-platt-components/_status/) and peers |
| Logs | launcher [slurm-launch-28470.out](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/007-salamander-a0-b050-threshold-modernization/slurm-launch-28470.out) plus child job logs under the shared runner |
| Registry | [experiment_registry.jsonl](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/007-salamander-a0-b050-threshold-modernization/artifacts/cross_val/route_surface/007-sal28-route-s030-ratio-platt-components/experiment_registry.jsonl) and peers |
| Other | [cv_summary.json](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/007-salamander-a0-b050-threshold-modernization/artifacts/cross_val/route_surface/007-sal28-route-multi-soft-matches-platt-components/cv_summary.json), [launch_manifest.json](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/007-salamander-a0-b050-threshold-modernization/artifacts/launches/route_surface/launch_manifest.json) |

## Next Steps

- Stop `SAL-28` at route review. Do not launch `budget_surface`, `core4_fusion`, or `learned_fusion` on the current branch.
- Run a clean current-code control that reproduces the older `k050_b050` single-channel setup and directly compares graph stats against `SAL-28` base to explain why the candidate graph weakened so sharply.
- If threshold modernization is retried, move it onto a stronger branch only:
  - higher-recall shortlist such as `k300_b300`, or
  - the stronger Salamander square-pad / segmented branch where region selection is already helping local discriminability.
- Use pair benchmarking before grouped CV to test whether extra threshold or confidence channels add non-collinear signal at all.
