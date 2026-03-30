# Results: 003-salamander-a0-local-budget-bootstrap

**Status**: `valid`
**Date Completed**: 2026-03-17
**Author**: Codex
**Decision Impact**: use `k300_b300` as the raw-A0 Salamander local branch for later ARI-first scouting; keep `k050_b050` as the low-cost control; do not change the shared Salamander default or working knowledge from this single-fold result.

## Summary

This gating question is now answered.

On the same raw A0 Salamander stack with one `wt_aliked_lg` local channel, `k050_b050` already proves that local matching helps: it improves the workspace raw-A0 baseline from `ari_selected=0.1870` to `0.2266` while keeping the original shortlist budget. The denser shortlist branch `k300_b300` then improves further to `0.2917` (`+0.0651` over `k050_b050`, `+0.1047` over the baseline), with the same channel, same raw preprocessing, same fusion, and the same tuned `components` threshold (`0.92`).

The win is not free. Validation local scoring grows from `3,523` to `21,321` pairs and test local scoring from `9,029` to `76,052` pairs. Wall-clock runtime rises from `4.72` to `20.43` minutes. Under the repo's ARI-first objective that cost is still acceptable for raw-A0 branch selection, but it is too expensive and too single-fold-specific to treat as a new shared Salamander default.

One important caveat: on the capped validation set (`n_val=207`), the dense branch is effectively exhaustive (`k_eff=206` after self-exclusion). That explains why shortlist coverage becomes perfect on validation and is useful as a ceiling diagnostic, but it should not be overinterpreted as a generally stable operating point without broader fold coverage.

## Compare Against

- Competition host baseline: [animalclef-2026-baseline.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/examples/animalclef-2026-baseline.py) uses MegaDescriptor + DBSCAN for `SalamanderID2025`; this experiment instead tests the staged package with connected-components clustering and one `wt_aliked_lg` local channel.
- Workspace baseline: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/001-baseline-megadescriptor/results.md) reports raw-A0 Salamander `ari_selected=0.1870`.
- Current best-known Salamander setting: [working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md) and [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/001-salamander-aliked-operating-point/results.md) record `SAL-08` `le448-kp1536` at 5-fold mean `ari_selected=0.3141`; that is not a like-for-like raw-A0 comparison.

## Key Metrics

Note: ARI / Pairwise / BCubed metrics below are the nested-eval metrics from the validation stage (`nested_eval_size=62`). The shortlist-coverage numbers later in this file are derived separately from the full capped validation graph (`n_val=207`) using `val_knn_indices.npy`.

### Primary Metric

| Scope | ARI | Delta vs raw A0 baseline | Delta vs `k050_b050` | Notes |
|------|----:|-------------------------:|---------------------:|-------|
| Raw A0 baseline | `0.1870` | `0.0000` | `-0.0396` | Global only, no local matching |
| `k050_b050` | `0.2266` | `+0.0396` | `0.0000` | Local matching helps even at the original shortlist budget |
| `k300_b300` | `0.2917` | `+0.1047` | `+0.0651` | Best ARI, but much more expensive |

### Secondary Metrics

| Scope | Pairwise F1 | Pairwise Recall | BCubed F1 | BCubed Recall | Val Local Pairs | Runtime |
|------|-------------:|----------------:|----------:|--------------:|----------------:|--------:|
| `k050_b050` | `0.2353` | `0.1333` | `0.5861` | `0.4145` | `3,523` | `4.72` min |
| `k300_b300` | `0.3019` | `0.1778` | `0.6114` | `0.4403` | `21,321` | `20.43` min |

### Test Artifact Cluster Profile (`clusters.csv`)

| Scope | n_test | Clusters | Singleton Clusters | Singleton Rate | Max Cluster Size | Largest Cluster Share |
|------|-------:|---------:|-------------------:|---------------:|-----------------:|----------------------:|
| Raw A0 baseline | `689` | `611` | `584` | `0.9558` | `33` | `0.0479` |
| `k050_b050` | `689` | `535` | `490` | `0.9159` | `44` | `0.0639` |
| `k300_b300` | `689` | `549` | `510` | `0.9290` | `36` | `0.0522` |

### Shortlist Coverage (Derived from `val_knn_indices.npy` on the Full Capped Validation Set)

| Scope | Query Recall | Unique True Pairs Reached in Top-K | True Pairs in Mutual Shortlist | Notes |
|------|--------------|------------------------------------|-------------------------------|-------|
| `k050_b050` | `152 / 207` (`73.4%`) | `160 / 338` (`47.3%`) | `116 / 338` (`34.3%`) | Same shortlist budget as the raw-A0 baseline |
| `k300_b300` | `207 / 207` (`100.0%`) | `338 / 338` (`100.0%`) | `338 / 338` (`100.0%`) | Effective `k=206` because `n_val=207`, so this is exhaustive on the capped validation set |

## Reproducibility

| Field | Value |
|------|-------|
| Config paths | `configs/01-a0-wt-aliked-lg-k050-b050.yaml`, `configs/02-a0-wt-aliked-lg-k300-b300.yaml` |
| Output dirs | `artifacts/01-a0-wt-aliked-lg-k050-b050/`, `artifacts/02-a0-wt-aliked-lg-k300-b300/` |
| Registry path | `artifacts/experiment_registry.jsonl` |
| Job ID(s) | `28276` (`k050_b050`), `28277` (`k300_b300`) |
| Dataset scope | `SalamanderID2025` only |
| Split strategy / fold | `identity_group_kfold`, outer fold `0`, nested tuning inner fold `0/3` |
| Seed | `42` |
| Runtime | `283s` (`k050_b050`), `1226s` (`k300_b300`) wall-clock from `_status/final.json` |
| Status bundles | `artifacts/<variant>/_status/{started,progress,heartbeat,final,review_bundle}.json` plus `done.ok` |

## Artifact Validity Checks

- Log health: clean by status contract. Both runs wrote `_status/done.ok`, `final.json` with `state=succeeded`, and `review_bundle.json` with `review_ready=true`. I did not need log tailing because the only suspicious signal was the expected `partial_submission`.
- Partial-dataset caveat: yes. Each `submission.csv` has `2409` rows with `1720` backfilled `cluster_error_0` labels for non-Salamander benchmark rows. That is acceptable for local review and not acceptable for a final submission.
- Submission / summary integrity: good. Both runs wrote `summary.json`, `submission.csv`, per-dataset `diagnostics.json`, `val_knn_indices.npy`, `test_knn_indices.npy`, and registry entries with correct `config_path`.
- Reused outputs or stale artifacts: none observed. Job IDs `28276` and `28277` and the `final.json` timestamps line up with the artifact trees created on `2026-03-17`.
- Status contract integrity: good. Unlike grouped-CV variant roots, these single-run roots satisfy the expected `_status/` contract.
- Trust level: valid fold-0 branch-selection evidence only, not a 5-fold promotion for overall Salamander defaults.

## Pipeline QA

- Config/registry consistency: good. Registry, `summary.json`, and `_status/final.json` agree on both variants, their config paths, and their job IDs.
- Evaluation protocol caveat: ARI is reported on the nested-eval subset (`62` images), while shortlist coverage was derived from the full capped validation set (`207` images). These should not be conflated.
- High-K caveat: on validation, `k=300` truncates to `k_eff=206` after self-exclusion, so its `100%` shortlist coverage is expected on this specific capped split and is more informative as a coverage ceiling than as a directly generalizable operating point.
- Test-profile caveat: `k300_b300` wins on ARI, but the unlabeled test cluster profile is slightly more fragmented than `k050_b050` (`549 / 510` clusters/singletons vs `535 / 490`). This is an ARI-first branch-selection result, not a blanket graph-quality win.
- Error summary: none.

## Analysis

### 1. The original shortlist budget is already enough to prove the local channel matters

`k050_b050` beats the raw A0 baseline by `+0.0396` ARI, `+0.0392` Pairwise F1, and `+0.0253` BCubed F1 while holding the original shortlist budget. Test fragmentation also improves materially versus the baseline (`611 -> 535` clusters, `584 -> 490` singleton clusters). That is the cleanest answer to the first gating question: raw-A0 Salamander benefits from adding one `wt_aliked_lg` local channel even before moving to a denser shortlist.

### 2. The denser shortlist wins on ARI because it exposes far more true pairs, not because it makes the test profile obviously cleaner

Moving to `k300_b300` raises nested-eval ARI by another `+0.0651` over `k050_b050`. The derived shortlist coverage explains why: the mutual shortlist contains only `116 / 338` true validation pairs at `50/50`, but `338 / 338` at `300/300` on the capped validation set.

The cost is large and real:

- runtime `4.72 -> 20.43` minutes (`4.3x`)
- validation local pairs `3,523 -> 21,321` (`6.1x`)
- test local pairs `9,029 -> 76,052` (`8.4x`)

The unlabeled test cluster profile does not become cleaner with the dense branch. `k300_b300` actually produces slightly more test clusters and singletons than `k050_b050` (`549 / 510` vs `535 / 490`). Under the repo's ARI-first objective, that does not outweigh the validation ARI gain, but it is a real tradeoff and argues against treating `k300_b300` as a generally safer default.

### 3. Decision

For later raw-A0 local scouting, use `k300_b300` as the ARI-first branch and keep `k050_b050` as the low-cost control. Do not update `docs/concepts/working-knowledge.md` from this experiment: the evidence is single-fold, the validation coverage ceiling is partly an artifact of `n_val=207`, and the reviewed Salamander default remains the stronger square-pad `SAL-08` stack at `0.3141` mean ARI.

## Knowledge Update

- Working-knowledge change required: no
- Why not: this experiment is a raw-A0 single-fold branch-selection check, not a reviewed replacement for the current Salamander default. Its durable takeaway is local to follow-up planning: `k300_b300` is the better ARI-first raw-A0 scouting branch, while `k050_b050` remains the cheap control.

## Artifacts

| Type | Location |
|------|----------|
| Configs | [configs](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/003-salamander-a0-local-budget-bootstrap/configs) |
| Registry | [experiment_registry.jsonl](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/003-salamander-a0-local-budget-bootstrap/artifacts/experiment_registry.jsonl) |
| `k050_b050` summary | [summary.json](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/003-salamander-a0-local-budget-bootstrap/artifacts/01-a0-wt-aliked-lg-k050-b050/summary.json) |
| `k300_b300` summary | [summary.json](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/003-salamander-a0-local-budget-bootstrap/artifacts/02-a0-wt-aliked-lg-k300-b300/summary.json) |
| `k050_b050` diagnostics | [diagnostics.json](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/003-salamander-a0-local-budget-bootstrap/artifacts/01-a0-wt-aliked-lg-k050-b050/SalamanderID2025/diagnostics.json) |
| `k300_b300` diagnostics | [diagnostics.json](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/003-salamander-a0-local-budget-bootstrap/artifacts/02-a0-wt-aliked-lg-k300-b300/SalamanderID2025/diagnostics.json) |
| `k050_b050` status bundle | [_status](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/003-salamander-a0-local-budget-bootstrap/artifacts/01-a0-wt-aliked-lg-k050-b050/_status) |
| `k300_b300` status bundle | [_status](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/003-salamander-a0-local-budget-bootstrap/artifacts/02-a0-wt-aliked-lg-k300-b300/_status) |
| Experiment overview | [README.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/003-salamander-a0-local-budget-bootstrap/README.md) |

## Next Steps

- Use `k300_b300` as the pinned shortlist branch for [004-salamander-a0-wildfusion-ladder](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/004-salamander-a0-wildfusion-ladder) when the goal is ARI-first raw-A0 local scouting.
- Keep `k050_b050` available as the low-cost control for ablations that need baseline-comparable pair budgets.
- Materialize `pairbench` configs on the winning branch and run the wildlife-tools channels one at a time.
- If this raw-A0 branch starts driving broader decisions, confirm it on additional folds or grouped CV before promoting any conclusion beyond local scouting.
