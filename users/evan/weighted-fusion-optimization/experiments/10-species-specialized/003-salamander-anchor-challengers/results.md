# Results: Salamander Anchor Challengers

**Status**: `valid`
**Date Completed**: 2026-03-17
**Author**: Codex
**Decision Impact**: keep as diagnostic; do not use these submission-time ARIs to challenge the grouped-CV `SAL-08` anchor

## Summary

This folder is no longer config-only. The two submission-time Salamander probes completed successfully on 2026-03-17 and wrote clean `summary.json`, `submission.csv`, `_status/`, and registry artifacts under `artifacts/submission/`.

The important finding is interpretive, not promotional. The anchor submission config scored `ari_selected=0.1820`, and the `rawavg` challenger dropped further to `0.1383`, but these are `single_holdout` nested-eval diagnostics, not the grouped 5-fold CV protocol used for `SAL-08` selection. They should therefore be treated as Kaggle-probe diagnostics only, not as direct evidence that the reviewed `0.3141` Salamander anchor has regressed.

## Compare Against

- Competition host baseline: `examples/animalclef-2026-baseline.py` uses MegaDescriptor + DBSCAN for `SalamanderID2025`; no directly comparable local-matching `single_holdout` artifact is stored in this workspace.
- Workspace baseline: `experiments/01-baseline/001-baseline-megadescriptor/results.md` reports grouped-CV Salamander `ari_selected=0.1870`.
- Previous best-known for target species/stage: `experiments/05-local-matching/001-salamander-aliked-operating-point/results.md` reports grouped 5-fold mean `ari_selected=0.3141` for `le448-kp1536`.
- Most relevant challenger prior: `experiments/03-global-embeddings/001-salamander-multiview-retrieval-sweep/results.md` reports grouped 5-fold `default-plus-raw-avg` `ari_selected=0.2822` versus `0.2821` for the paired control, with higher variance and no promotion.

## Key Metrics

### Primary Metric

| Variant | Protocol | ARI | Delta vs anchor probe | Notes |
|------|----------|----:|-----------------------:|-------|
| `salamander-anchor-le448-kp1536-submission` | `single_holdout` nested eval | `0.1820` | `0.0000` | completed cleanly; not comparable to grouped-CV `0.3141` |
| `salamander-anchor-le448-kp1536-rawavg-submission` | `single_holdout` nested eval | `0.1383` | `-0.0437` | clear negative result versus anchor on this probe protocol |

### Secondary Metrics

| Variant | Pairwise F1 | BCubed F1 | Threshold | Pred Clusters | Singleton Rate | Val Pairs | Test Pairs | Notes |
|------|-------------:|----------:|----------:|--------------:|---------------:|----------:|-----------:|-------|
| `anchor` | `0.1841` | `0.5870` | `0.94` | `170` | `0.9000` | `8621` | `10214` | still highly fragmented on nested eval |
| `rawavg` | `0.1397` | `0.5769` | `0.94` | `176` | `0.9205` | `7676` | `9438` | sparser graph, lower recall, more fragmentation |

## Reproducibility

| Field | Value |
|------|-------|
| Config paths | `experiments/10-species-specialized/003-salamander-anchor-challengers/configs/salamander-anchor-le448-kp1536-submission.yaml`; `experiments/10-species-specialized/003-salamander-anchor-challengers/configs/salamander-anchor-le448-kp1536-rawavg-submission.yaml` |
| Output dirs | `experiments/10-species-specialized/003-salamander-anchor-challengers/artifacts/submission/salamander-anchor-le448-kp1536`; `experiments/10-species-specialized/003-salamander-anchor-challengers/artifacts/submission/salamander-anchor-le448-kp1536-rawavg` |
| Registry path | `experiments/10-species-specialized/003-salamander-anchor-challengers/artifacts/submission/experiment_registry.jsonl` |
| Job IDs | status bundles report `28275` for `anchor` and `28273` for `rawavg`; launcher logs are `slurm-28273_1.*` and `slurm-28273_2.*` |
| Dataset scope | `SalamanderID2025` only |
| Split strategy / fold | `single_holdout`, with nested tuning enabled and nested eval on `191` images from a `568`-row validation pool |
| Seed | `42` |
| Runtime | validation + test completed cleanly for both runs; see `slurm-28273_1.out` and `slurm-28273_2.out` |

## Artifact Validity Checks

- Log health: clean. The submission probe logs show no `Traceback`, `ERROR`, or failed-run markers.
- Partial-dataset caveat: yes. These are Salamander-only outputs, so `submission.csv` backfills non-Salamander rows with `cluster_error_0` by design.
- Submission / summary integrity: good. Both variant roots contain `summary.json`, `submission.csv`, `SalamanderID2025/clusters.csv`, `diagnostics.json`, `_status/`, and `done.ok`.
- Reused outputs or stale artifacts: no stale output reuse inside `artifacts/submission/`, but this `results.md` previously incorrectly said "not run" and has been corrected in this task.
- Status contract integrity: good for the completed submission runs. `_status/final.json` and `_status/review_bundle.json` are present in both variant roots.
- Trust level: good for documenting what the submission-time probes did; low for default-selection decisions because the protocol is not the grouped-CV benchmark used for Salamander model choice.

## Pipeline QA

- Config/registry consistency: good. The registry entries match the executed submission configs and output directories.
- Evaluation protocol issue: major comparability caveat. These runs use `single_holdout`, not `identity_group_kfold`, so their `ari_selected` values should not be compared directly to grouped-CV results such as `008` `tta-vflip` (`0.2821`) or `SAL-08` `le448-kp1536` (`0.3141`).
- Metric-scope caveat: the reported validation ARI is computed on the nested eval subset after splitting the `568`-row validation pool into `fit=377` and `eval=191`, then refitting deployment clustering on the full validation pool. That is appropriate for deployment probing and harsher/noisier than the grouped-CV summaries used elsewhere in Salamander selection.
- Error summary: no runtime or artifact-integrity failures found; the issue here was stale experiment documentation and protocol mismatch in interpretation.

## Analysis

These results look "bad" mainly because the folder's completed runs are not the runs the summary text said they were. The executed files are the `*-submission.yaml` variants, and both explicitly switch the experiment to `single_holdout`. In the current pipeline, that means the full labeled Salamander train set is used as the holdout source, a capped validation pool is constructed, and `ari_selected` is then measured on the inner nested eval subset rather than on grouped outer folds. That is why the local metric drops from the reviewed grouped-CV anchor `0.3141` to `0.1820` here without implying a regression in the underlying `SAL-08` stack.

Within this submission-time protocol, the anchor is still the better of the two candidates. It reaches `0.1820` with `170` predicted eval clusters and `90.0%` singleton rate, which already indicates a strongly under-connected Salamander graph on this split. The `rawavg` challenger then makes the graph even sparser: validation pairs fall from `8621` to `7676`, test pairs from `10214` to `9438`, predicted eval clusters rise from `170` to `176`, singleton rate rises from `0.9000` to `0.9205`, and ARI falls by `0.0437`. That is the same basic failure mode already seen in the reviewed multiview experiment: the extra raw view sometimes helps, but on average it tends to remove too many same-ID links and increase fragmentation.

So the correct conclusion is narrow. These completed submission probes are useful for Kaggle row-substitution workflows and for confirming that `rawavg` is still not a trustworthy promotion candidate on top of `SAL-08`. They are not the right artifacts for deciding whether `SAL-08` itself is still the best reviewed Salamander default.

## Knowledge Update

- Working-knowledge change required: no
- If no: there is no new grouped-CV evidence here, and the only completed challenger remains a negative result on a non-comparable submission-time protocol

## Artifacts

| Type | Location |
|------|----------|
| Config(s) | `experiments/10-species-specialized/003-salamander-anchor-challengers/configs/` |
| Anchor summary | `experiments/10-species-specialized/003-salamander-anchor-challengers/artifacts/submission/salamander-anchor-le448-kp1536/summary.json` |
| Rawavg summary | `experiments/10-species-specialized/003-salamander-anchor-challengers/artifacts/submission/salamander-anchor-le448-kp1536-rawavg/summary.json` |
| Status bundles | `experiments/10-species-specialized/003-salamander-anchor-challengers/artifacts/submission/salamander-anchor-le448-kp1536/_status/`; `experiments/10-species-specialized/003-salamander-anchor-challengers/artifacts/submission/salamander-anchor-le448-kp1536-rawavg/_status/` |
| Logs | `experiments/10-species-specialized/003-salamander-anchor-challengers/slurm-28273_1.out`; `experiments/10-species-specialized/003-salamander-anchor-challengers/slurm-28273_2.out` |
| Registry | `experiments/10-species-specialized/003-salamander-anchor-challengers/artifacts/submission/experiment_registry.jsonl` |
| Other | `experiments/10-species-specialized/003-salamander-anchor-challengers/README.md` |

## Next Steps

- Run grouped CV for `configs/salamander-anchor-le448-kp1536.yaml` and `configs/salamander-anchor-le448-kp1536-rawavg.yaml` if you want a real like-for-like anchor-vs-challenger comparison.
- Use the existing submission artifacts only for Salamander-row splicing into a full multi-species submission.
- Do not compare the `0.1820` and `0.1383` submission-probe ARIs directly against grouped-CV Salamander benchmarks in future reviews.
