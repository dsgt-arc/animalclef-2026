# Results: 009-salamander-squarepad-body-tta-sweep

**Status**: `valid`
**Date Completed**: 2026-03-16
**Author**: Codex
**Decision Impact**: keep `009` as reviewed supporting evidence only; do not change the Salamander default or replace the `007` body no-TTA control

## Summary

The completed 5-fold confirmation shows that body-base `tta-vflip` is the best variant inside this experiment, but only narrowly. It reaches mean `ari_selected=0.2565`, which is only `+0.0106` above the exact body no-TTA control `tta-off` at `0.2459`, with much higher fold variance (`0.0892` vs `0.0357`). `tta-hflip` does not hold up in CV and finishes slightly below the body no-TTA control at `0.2406`.

That is not strong enough to promote this branch. `009` body `tta-vflip` stays below the reviewed raw-base `008` `tta-vflip` mean of `0.2821` by `-0.0256`, and well below the current reviewed Salamander best-known `SAL-08` `le448-kp1536` at `0.3141` by `-0.0576`. Practical conclusion: `tta-vflip` helps some body-base folds, but the gain is too small and unstable to justify replacing either the `007` body no-TTA control or the stronger TTA-enabled Salamander defaults.

## Compare Against

- Competition host baseline: [animalclef-2026-baseline.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/examples/animalclef-2026-baseline.py), which uses MegaDescriptor + DBSCAN for `SalamanderID2025` without this repo's later square-pad local stack.
- Workspace baseline: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/001-baseline-megadescriptor/results.md), which reports Salamander `ari_selected=0.1870`.
- Non-TTA control for this branch: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/007-salamander-squarepad-local-ari-search/results.md), where `squarepad-body-aliked-ratio` reached 5-fold mean `ari_selected=0.2459`.
- Previous reviewed TTA leader for this stage: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/008-salamander-squarepad-tta-sweep/results.md), where raw-base `tta-vflip` reached 5-fold mean `ari_selected=0.2821`.
- Current overall Salamander best-known: [working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md) and [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/001-salamander-aliked-operating-point/results.md), where `le448-kp1536` reached 5-fold mean `ari_selected=0.3141`.

## Key Metrics

### Primary Metric

| Variant | 5-fold Mean ARI | Std ARI | Fold Wins | Delta vs body `tta-off` | Delta vs `008` raw `tta-vflip` | Delta vs `SAL-08` `le448-kp1536` | Decision |
|------|-----------------:|--------:|----------:|-------------------------:|--------------------------------:|----------------------------------:|----------|
| `tta-vflip` | `0.2565` | `0.0892` | `2 / 5` | `+0.0106` | `-0.0256` | `-0.0576` | Best in `009`, but not promotable |
| `tta-off` | `0.2459` | `0.0357` | `2 / 5` | `0.0000` | `-0.0362` | `-0.0682` | Exact `007` body-control reproduction |
| `tta-hflip` | `0.2406` | `0.0816` | `1 / 5` | `-0.0053` | `-0.0415` | `-0.0735` | Reject as default candidate |

### Secondary Metrics

| Variant | Mean Pairwise F1 | Mean BCubed F1 | Mean Singleton Rate | Mean Pred Clusters | Mean Seconds/Fold | Runtime vs `tta-off` |
|------|------------------:|----------------:|---------------------:|-------------------:|------------------:|---------------------:|
| `tta-vflip` | `0.2694` | `0.5703` | `0.7320` | `49.8` | `3121.5` | `+24.3%` |
| `tta-off` | `0.2600` | `0.5664` | `0.7147` | `48.8` | `2512.3` | `0.0%` |
| `tta-hflip` | `0.2525` | `0.5632` | `0.7408` | `51.0` | `3140.9` | `+25.0%` |

### Fold-by-Fold ARI

| Fold | `tta-off` | `tta-vflip` | `tta-hflip` | Winner |
|------|----------:|------------:|------------:|--------|
| `0` | `0.2829` | `0.3873` | `0.3443` | `tta-vflip` |
| `1` | `0.2081` | `0.1720` | `0.1503` | `tta-off` |
| `2` | `0.2783` | `0.2857` | `0.2787` | `tta-vflip` |
| `3` | `0.2495` | `0.2626` | `0.2647` | `tta-hflip` |
| `4` | `0.2107` | `0.1749` | `0.1651` | `tta-off` |

## Reproducibility

| Field | Value |
|------|-------|
| Base config path | `experiments/02-preprocessing/009-salamander-squarepad-body-tta-sweep/config.yaml` |
| Discovery generated configs | `experiments/02-preprocessing/009-salamander-squarepad-body-tta-sweep/artifacts/generated_configs/` |
| CV generated configs | `experiments/02-preprocessing/009-salamander-squarepad-body-tta-sweep/artifacts/cross_val/generated_configs/` |
| CV comparison bundle | `experiments/02-preprocessing/009-salamander-squarepad-body-tta-sweep/artifacts/cross_val/comparison_tta_cv_variants.json` and `.md` |
| Launch manifest | `experiments/02-preprocessing/009-salamander-squarepad-body-tta-sweep/artifacts/cross_val/launch_manifest.json` |
| Job ID(s) | discovery sweep `28101`; failed first CV launcher `28134`; fixed CV launcher `28141`; CV array `28142_[0-2]`; CV compare `28143` |
| Dataset scope | `SalamanderID2025` only |
| Split strategy / folds | `identity_group_kfold`, outer folds `0..4`, nested tuning inner fold `0/3` per outer fold |
| Seed | `42` |

## Artifact Validity Checks

- Log health: `slurm-cv-launch-28141.out`, `slurm-cv-28142_*.{out,err}`, `slurm-cv-compare-28143.out`, and `artifacts/cross_val/compare-28143.log` show no `Traceback`, `ERROR`, or failed-run markers. The compare job emits one benign `VIRTUAL_ENV` path warning while creating its temp environment.
- Cross-validation integrity: all three CV variants have `done.ok`, `final.json`, `experiment_registry.jsonl`, and five fold-level `summary.json` files. `launch_manifest.json` correctly records `array_job_id=28142` and `compare_job_id=28143`.
- Partial-dataset caveat: yes. This is Salamander-only, so submissions intentionally backfill other benchmark rows with `cluster_error_0`.
- Reused outputs or stale artifacts: the old launcher `28134` is stale and should not be cited. The authoritative CV artifact set is `28141` + `28142` + `28143`.
- Status contract integrity: the per-variant CV `_status/review_bundle.json` files are false negatives. They incorrectly report missing `summary`, `submission`, and `registry` because the CV variant root stores fold-level `summary.json` files instead of a single run-level root summary. The real artifacts are present and internally consistent.
- Reproducibility wrinkle: discovery and CV fold `0` match exactly for `tta-off` and `tta-hflip`, but `tta-vflip` moves from discovery `0.3795` to CV fold `0` `0.3873` on identical split metadata and the same selected threshold `0.92`. That looks like minor rerun nondeterminism or stale-cache drift, not a split mismatch, and it does not change the ranking.
- Trust level: high for the reviewed 5-fold ranking inside `009`; not sufficient for a default change.

## Pipeline QA

- Config/registry consistency: good. `tta-off` exactly reproduces the `007` body-ratio 5-fold mean (`0.2459`), which confirms that `009` is pinned to the intended non-TTA base.
- Evaluation protocol issues: none that invalidate the result. The original review question was specifically whether body-base TTA could beat the reviewed controls on 5-fold ARI; the final CV artifacts answer that directly.
- Implementation concerns: the CV status-contract bug still needs a runner fix, because automated review currently misclassifies valid CV roots as missing-artifact failures.
- Error summary: the only actual run failure tied to this experiment was the superseded first launcher `28134`, which failed before child-job submission due to missing `export CONFIG_NAMES_CSV`.

## Analysis

`tta-vflip` is the right winner if the question is only "which TTA policy is best on the `007` body base?" It has the highest mean ARI, highest mean pairwise F1, and highest mean BCubed F1 in the reviewed 5-fold run.

But the more important ARI-first question is whether that win is strong enough to matter. It is not. The gain over body `tta-off` is only `+0.0106`, and the fold pattern is not stable: `tta-vflip` wins only folds `0` and `2`, `tta-off` wins folds `1` and `4`, and `tta-hflip` steals fold `3`. That is a very different signal from `008`, where raw-base `tta-vflip` won all five folds.

Most plausible reason: body masking already removes enough nuisance variation that TTA has diminishing returns on this branch. When vertical flipping helps, it helps meaningfully; fold `0` gets `+0.1044` and fold `2` gets `+0.0074`. But in folds `1` and `4`, the extra flipped view appears to add more noise than useful invariance, pulling ARI down by `-0.0361` and `-0.0358`. The secondary metrics tell the same story: `tta-vflip` edges out `tta-off` on mean pairwise and BCubed, but only by small margins, while costing about `24%` more runtime.

The question worth asking next is not "should we use body-base TTA?" because this review says no. The better question is why the stronger body-local branch does not translate the clear raw-branch `vflip` gain from `008`. The most likely explanations are:

1. The body mask already canonicalizes enough of the image that TTA adds only marginal extra signal.
2. The body-masked branch may preserve orientation-specific cues that vertical flipping partially corrupts on some folds.
3. The TTA branch may be slightly more sensitive to inference or retrieval-score nondeterminism, which would fit the small discovery-vs-CV fold-0 drift seen only on `tta-vflip`.

## Knowledge Update

- Working-knowledge change required: yes
- If yes: record that body-base `tta-vflip` is a reviewed supported signal but not a new default. Done in this task.

## Artifacts

| Type | Location |
|------|----------|
| Proposal | `experiments/02-preprocessing/009-salamander-squarepad-body-tta-sweep/proposal.md` |
| Base config | `experiments/02-preprocessing/009-salamander-squarepad-body-tta-sweep/config.yaml` |
| Discovery comparison | `experiments/02-preprocessing/009-salamander-squarepad-body-tta-sweep/artifacts/comparison_tta_variants.json` and `.md` |
| CV comparison | `experiments/02-preprocessing/009-salamander-squarepad-body-tta-sweep/artifacts/cross_val/comparison_tta_cv_variants.json` and `.md` |
| Winning CV summary | `experiments/02-preprocessing/009-salamander-squarepad-body-tta-sweep/artifacts/cross_val/tta-vflip/cv_summary.json` |
| Control CV summary | `experiments/02-preprocessing/009-salamander-squarepad-body-tta-sweep/artifacts/cross_val/tta-off/cv_summary.json` |
| Compare log | `experiments/02-preprocessing/009-salamander-squarepad-body-tta-sweep/artifacts/cross_val/compare-28143.log` |
| Launch logs | `experiments/02-preprocessing/009-salamander-squarepad-body-tta-sweep/slurm-cv-launch-28141.out` and `slurm-cv-launch-28141.err` |

## Next Steps

- Do not rerun `009` as a promotion candidate on the current stack.
- Keep `007` body `tta-off` as the reviewed no-TTA comparison anchor.
- Keep TTA-enabled Salamander comparisons anchored to the stronger reviewed paths from `008` and especially `SAL-08`, not to `009`.
- If this question is revisited, do it only after the body-based local branch changes materially enough that TTA could plausibly behave differently.
