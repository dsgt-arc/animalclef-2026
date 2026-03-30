# Results: 006-salamander-a0-linear-vs-logistic-followup

**Status**: `valid`
**Last Updated**: 2026-03-18
**Author**: Codex
**Decision Impact**: fold-`0` scout does not justify grouped-CV promotion for `logistic`; both linear controls tie for the top ARI and stay ahead of the learned-fusion challenger

## Comparison Anchors

- Competition host baseline: `examples/animalclef-2026-baseline.py`
- Workspace baseline: `experiments/01-baseline/001-baseline-megadescriptor` Salamander `ari_selected=0.1870`
- Current best-known reviewed route:
  - `experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision`
  - grouped 5-fold mean `ari_selected=0.4586`
  - raw wildlife core-4 `matches + platt + powell_linear`
- Upstream selector:
  - `experiments/07-fusion/005-salamander-a0-random-dirichlet-robustness`
  - use the winning linear control from `005` as the default comparator when launching this pack

## Planned Variants

| Variant | Intent |
|---------|--------|
| `linear-rd-default-control` | compare logistic against the default `random_dirichlet` linear route |
| `linear-rd-1024-sparse-control` | compare logistic against the higher-budget sparse linear route if that wins `005` |
| `logistic-default` | first learned-fusion challenger on the same core-4 stack |

## Fold-0 Outcome

| Variant | ARI (`ari_selected`) | ARI (`ari_agglo`) | Pairwise F1 | BCubed F1 | Selected threshold | Notes |
|---------|----------------------:|------------------:|------------:|----------:|-------------------:|-------|
| `linear-rd-default-control` | `0.5562` | `0.4653` | `0.5692` | `0.7465` | `0.35` | tied best |
| `linear-rd-1024-sparse-control` | `0.5562` | `0.4653` | `0.5692` | `0.7465` | `0.35` | tied best |
| `logistic-default` | `0.4956` | `0.4334` | `0.5082` | `0.7277` | `0.12` | loses to both linear controls |

## Conclusion

- `logistic-default` underperformed both linear controls on fold `0` by `0.0606` ARI.
- The two linear controls are numerically identical on this scout fold, so the extra `1024` random-dirichlet budget did not buy a measurable gain here.
- Both linear controls exceed the current reviewed grouped-CV anchor `0.4586` on this single fold, but that is not enough to replace the grouped-CV best-known route.

## Reproducibility

- Experiment path: `experiments/07-fusion/006-salamander-a0-linear-vs-logistic-followup`
- Launcher: `submit_linear_vs_logistic.sbatch`
- Configs:
  - `configs/linear-rd-default-control.yaml`
  - `configs/linear-rd-1024-sparse-control.yaml`
  - `configs/logistic-default.yaml`
- Runner script: `experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/run_single_fold_config.sbatch`
- Dataset: `SalamanderID2025`
- Outer-fold protocol: grouped CV fold `0` only, seed `42`
- Launch manifest: `artifacts/launches/fold0/launch_manifest.json`
- Submitted jobs file: `artifacts/launches/fold0/submitted_jobs.tsv`
- Child jobs:
  - `28465`: `006-sal26-linear-rd-1024-sparse-control`
  - `28466`: `006-sal26-linear-rd-default-control`
  - `28467`: `006-sal26-logistic-default`

## Launch Notes

- Use `CONFIG_NAMES_CSV` to narrow the launch after `005` finishes.
- Suggested default once `005` resolves:
  - winner is default linear route: `CONFIG_NAMES_CSV=006-sal26-linear-rd-default-control,006-sal26-logistic-default`
  - winner is sparse linear route: `CONFIG_NAMES_CSV=006-sal26-linear-rd-1024-sparse-control,006-sal26-logistic-default`
- Current relaunch mode uses single-fold outputs under `artifacts/fold0/`; the earlier grouped-CV attempt under `artifacts/cross_val/` was canceled mid-fold.

## Active Jobs

- None. All three fold-`0` child jobs completed successfully.

## Notes

- Earlier grouped-CV child jobs `28447`, `28448`, and `28449` were canceled before completion.
- Fold-`0` launcher job `28464` completed submission and exited after dispatching the current child jobs.
- Single-fold relaunch uses the same three variants, but writes into `artifacts/fold0/` to avoid mixing with the canceled grouped-CV partial outputs.
- All three child runs wrote `summary.json`, `diagnostics.json`, `_status/final.json`, `_status/review_bundle.json`, and `done.ok`.

## Artifact Checks

- Artifact health is good: all three fold-`0` runs finished with `done.ok` and produced the expected summary and status bundle files.
- This is a partial-dataset Salamander-only scout, so each `submission.csv` is intentionally backfilled for non-selected datasets and is not a final submission artifact.
- No evidence of a catastrophic logistic fallback is visible in the completed diagnostics, but `logistic` still lost cleanly on ARI.

## Knowledge Update Note

- Do not update `docs/concepts/working-knowledge.md` from fold-`0` results alone.
