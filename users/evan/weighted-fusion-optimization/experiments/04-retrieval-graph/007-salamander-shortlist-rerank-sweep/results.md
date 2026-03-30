# Results: 007-salamander-shortlist-rerank-sweep

**Status**: `valid`
**Date Completed**: 2026-03-16
**Author**: Codex
**Decision Impact**: keep as diagnostic; retain the mutual-raw control, reject rerank and non-mutual promotion, and treat `k050-b030-mutual-on-raw` as the only optional low-priority CV challenger if graph safety becomes worth trading against raw fold-0 ARI

## Summary

This experiment finished as a valid fold-0 discovery sweep, not a cross-validated promotion. The exact control `control-k050-b050-mutual-on-raw` remained the best ARI point at `0.3647`, with `k075-b050-mutual-on-raw` and `k100-b050-mutual-on-raw` tying it exactly because they collapse back to the same effective post-prune shortlist. Non-mutual expansion and both k-reciprocal rerank settings were clear ARI regressions, while `k050-b030-mutual-on-raw` was the only near-tie safety challenger: `-0.0026` ARI, but materially lower cross-identity edge rate, lower largest-cluster share, and lower local-pair cost.

## Compare Against

- Competition host baseline: `examples/animalclef-2026-baseline.py` uses Salamander MegaDescriptor plus DBSCAN with no local matcher or retrieval rerank; there is no host-style fold-0 artifact inside this experiment, so use it as a method reference rather than a direct numeric compare target.
- Workspace baseline: `experiments/01-baseline/001-baseline-megadescriptor/results.md` reports Salamander `ari_selected=0.1870`.
- Previous best-known for the exact stage this sweep perturbs: `experiments/02-preprocessing/008-salamander-squarepad-tta-sweep/results.md` established the raw-base `tta-vflip` control at fold-0 `ari_selected=0.3647` and 5-fold mean `ari_selected=0.2821`; this sweep reproduces the fold-0 control exactly.
- Current overall Salamander best-known context: `experiments/05-local-matching/001-salamander-aliked-operating-point/results.md` later improved the full recipe to 5-fold mean `ari_selected=0.3141`, so `007` should not be interpreted as a new workspace best even where its fold-0 control is higher.

## Key Metrics

### Primary Metric

| Scope | ARI | Delta vs main compare target | Notes |
|------|-----|-------------------------------|-------|
| `control-k050-b050-mutual-on-raw` | `0.3647` | `0.0000` | exact fold-0 control; best ARI in the sweep |
| `k075-b050-mutual-on-raw` | `0.3647` | `0.0000` | deeper `k`, same effective post-prune shortlist as control |
| `k100-b050-mutual-on-raw` | `0.3647` | `0.0000` | deeper `k`, same effective post-prune shortlist as control |
| `k100-b075-mutual-on-raw` | `0.3647` | `0.0000` | ARI tie, but higher local-pair cost and worse validation graph purity |
| `k050-b030-mutual-on-raw` | `0.3621` | `-0.0026` | only near-tie challenger; much smaller shortlist and safer graph profile |
| `k050-b050-mutual-on-rr-k20-k6-l03` | `0.3473` | `-0.0173` | rerank hurts ARI and recall on the exact control |
| `k075-b050-mutual-on-rr-k20-k6-l03` | `0.3473` | `-0.0173` | same rerank loss on a deeper graph |
| `k050-b050-mutual-off-raw` | `0.3440` | `-0.0207` | asymmetric neighborhoods expand pair volume without recall gain |
| `k075-b050-mutual-on-rr-k30-k6-l03` | `0.3407` | `-0.0239` | strongest rerank setting tested is the worst ARI result |

### Secondary Metrics

| Scope | Pairwise F1 | BCubed F1 | Other | Notes |
|------|-------------|-----------|-------|-------|
| `control-k050-b050-mutual-on-raw` | `0.3802` | `0.6608` | `R@10/20/50=0.4783/0.5942/0.7488`; `val_local_pairs=3702`; `val_cross_id_after=0.9697`; `test_largest_cluster_share=0.3179` | best ARI operating point; no pruning because `b=k=50` |
| `k050-b030-mutual-on-raw` | `0.3761` | `0.6592` | `R@10/20/50=0.4783/0.5942/0.7488`; `val_local_pairs=2000`; `val_cross_id_after=0.9540`; `test_largest_cluster_share=0.2279` | same recall as control, but `-1702` validation local pairs and lower merge risk |
| `k050-b050-mutual-off-raw` | `0.3622` | `0.6503` | `R@10/20/50=0.4783/0.5942/0.7488`; `val_local_pairs=6648`; `val_cross_id_after=0.9773`; `test_largest_cluster_share=0.3004` | recall unchanged, but pair volume and cross-ID noise jump sharply |
| `k100-b075-mutual-on-raw` | `0.3802` | `0.6639` | `R@10/20/50=0.4783/0.5942/0.7488`; `val_local_pairs=6160`; `val_cross_id_after=0.9769`; `test_largest_cluster_share=0.3164` | tiny BCubed gain looks like extra fragmentation, not an ARI gain |
| `k050-b050-mutual-on-rr-k20-k6-l03` | `0.3651` | `0.6517` | `R@10/20/50=0.4300/0.5411/0.7101`; `val_local_pairs=3896`; `val_cross_id_after=0.9723`; `test_largest_cluster_share=0.2540` | rerank lowers retrieval recall before local matching can help |

## Reproducibility

| Field | Value |
|------|-------|
| Config path | `experiments/04-retrieval-graph/007-salamander-shortlist-rerank-sweep/config.yaml` plus 9 materialized configs under `artifacts/discovery/generated_configs/` |
| Output dir | `experiments/04-retrieval-graph/007-salamander-shortlist-rerank-sweep/artifacts/discovery/` |
| Registry path | `experiments/04-retrieval-graph/007-salamander-shortlist-rerank-sweep/artifacts/discovery/experiment_registry.jsonl` |
| Job ID(s) | launcher `28120`; variant array `28121` (`0-8%3`); compare job `28122`; concrete variant run logs `28139`, `28144`, `28145`, `28146`, `28148`, `28152`, `28153`, `28154`, and `28121` |
| Dataset scope | `SalamanderID2025` only |
| Split strategy / fold | `identity_group_kfold`, outer fold `0`, nested tuning enabled; no `artifacts/cross_val/` tree was produced |
| Seed | `42` |
| Runtime | about `36.1-40.5` minutes per discovery variant from `_status/final.json`; non-mutual and `k100-b075` were the slowest |
| Comparison bundle | `artifacts/discovery/comparison_shortlist_rerank_variants.{json,md}` |

## Artifact Validity Checks

- Log health: searched all `artifacts/discovery/*/run-*.log` files for `Traceback`, `ERROR`, `Exception`, `RuntimeError`, and `ValueError`; no matches were found.
- Partial-dataset caveat: yes, expected. Each `submission.csv` has `2409` rows with `1720` rows backfilled as `cluster_error_0` because this is a Salamander-only run.
- Submission / summary integrity: all 9 variants have `summary.json`, `submission.csv`, `_status/final.json`, `_status/review_bundle.json`, and `done.ok`; the registry has 9 entries; the comparison JSON/Markdown pair exists and matches the per-variant summaries.
- Reused outputs or stale artifacts: no evidence of stale metric files. Generated configs, registry entries, summaries, and comparison rows agree on `k`, `b`, `mutual_knn`, and rerank settings.
- Status contract integrity: per-variant status bundles are intact and review-ready. The only repeated suspicious signal is `partial_submission`, which is expected here.
- Trust level: valid for fold-0 discovery decisions and for deciding whether a CV follow-up is justified. Not sufficient to change Salamander working knowledge by itself.

## Pipeline QA

- Config/registry consistency: good. The materialized manifest, registry, per-run summaries, and comparison bundle all agree on the 9-variant matrix. Every variant selected the same validation threshold `0.92`, so differences are attributable to retrieval behavior rather than threshold drift.
- Evaluation protocol issues: this experiment stopped at discovery. There is no `artifacts/cross_val/` confirmation, so any promotion claim beyond fold-0 would be overstated.
- Implementation concerns: the recorded SLURM launcher, array, and compare logs show an older environment bootstrap that created task-local virtual environments under `/tmp/animalclef-esmit61-28120/...` and emitted `VIRTUAL_ENV=.venv` mismatch warnings. The checked-in `sbatch` scripts have since been corrected to use scratch-backed runtime paths. Treat this as launcher-compliance debt, not as evidence that the actual metrics are wrong.
- Error summary: no pipeline exceptions in the experiment outputs; only the historical `/tmp` bootstrap note above.

## Analysis

The main result is that the current mutual-raw control is already at the useful-recall ceiling for this fold. Increasing `k` from `50` to `75` or `100` while keeping `b_local=50` changes the pre-prune graph a lot, but not the effective shortlist the local matcher actually sees: validation local pairs stay at `3702`, test local pairs stay at `10214`, recall stays at `0.4783 / 0.5942 / 0.7488`, the selected threshold stays at `0.92`, and ARI stays exactly `0.3647`. That means the extra neighbors are being pruned away before they matter, so the plain control is the same model decision at lower conceptual complexity.

`k050-b030-mutual-on-raw` is the only variant that creates a real tradeoff rather than a clean loss. It keeps recall unchanged while pruning `1702` validation local pairs and `4413` test local pairs, lowering validation cross-identity edge rate from `0.9697` to `0.9540` and test largest-cluster share from `0.3179` to `0.2279`. The cost is small but real: `ari_selected` falls from `0.3647` to `0.3621`, pairwise F1 falls from `0.3802` to `0.3761`, and BCubed F1 falls from `0.6608` to `0.6592`. The likely interpretation is that `b=50` is still rescuing some true same-ID links that the smaller shortlist drops. Under strict ARI-first selection, that is not enough to replace the control. Under graph-safety or public-LB robustness concerns, it is the only discovery challenger that still merits consideration.

The non-mutual and rerank variants fail for more direct reasons. Turning off mutual filtering leaves recall unchanged but explodes validation local pairs from `3702` to `6648` and test local pairs from `10214` to `24236`, while worsening validation cross-identity edge rate from `0.9697` to `0.9773`; ARI then falls by `0.0207`. That is exactly the signature of added noisy asymmetric neighbors with no retrieval benefit. k-reciprocal rerank is worse: it reduces recall@10 from `0.4783` to `0.4300`, recall@20 from `0.5942` to `0.5411`, and recall@50 from `0.7488` to `0.7101`, with ARI dropping to `0.3473` or `0.3407`. On this Salamander stack, the base global ordering is already good enough that reranking appears to throw away useful same-ID candidates instead of repairing a broken neighborhood structure.

`k100-b075-mutual-on-raw` explains why ARI alone is the correct decision rule here. It ties the control on ARI and slightly improves BCubed F1 (`0.6639` vs `0.6608`), but it does so with `+2458` validation local pairs, `+6034` test local pairs, a worse validation cross-identity edge rate (`0.9769` vs `0.9697`), and a more fragmented test clustering (`305` clusters vs `290`, `251` singletons vs `224`). The small BCubed bump is consistent with extra fragmentation, not with a stronger ARI operating point. That makes it diagnostic, not promotable.

## Knowledge Update

- Working-knowledge change required: no.
- If no: this is discovery-only on the older `008`-pinned stack, and no variant beats or convincingly replaces the current Salamander default from `experiments/05-local-matching/001-salamander-aliked-operating-point`.

## Artifacts

| Type | Location |
|------|----------|
| Base config | `experiments/04-retrieval-graph/007-salamander-shortlist-rerank-sweep/config.yaml` |
| Materialized configs | `experiments/04-retrieval-graph/007-salamander-shortlist-rerank-sweep/artifacts/discovery/generated_configs/` |
| Discovery comparison | `experiments/04-retrieval-graph/007-salamander-shortlist-rerank-sweep/artifacts/discovery/comparison_shortlist_rerank_variants.json` and `.md` |
| Status bundles | `experiments/04-retrieval-graph/007-salamander-shortlist-rerank-sweep/artifacts/discovery/*/_status/` |
| Logs | `experiments/04-retrieval-graph/007-salamander-shortlist-rerank-sweep/artifacts/discovery/*/run-*.log`, `slurm-launch-28120.{out,err}`, `slurm-28121_*.{out,err}`, `slurm-compare-28122.{out,err}` |
| Registry | `experiments/04-retrieval-graph/007-salamander-shortlist-rerank-sweep/artifacts/discovery/experiment_registry.jsonl` |
| Launch manifest | `experiments/04-retrieval-graph/007-salamander-shortlist-rerank-sweep/artifacts/discovery/launch_manifest.json` |

## Next Steps

- Keep `k=50`, `b=50`, `mutual_knn=true`, `rerank=none` as the retrieval control for Salamander ARI-first work.
- Do not spend CV budget on non-mutual or rerank variants from this sweep.
- If a follow-up is still wanted, run a narrow 2-way CV of `control-k050-b050-mutual-on-raw` vs `k050-b030-mutual-on-raw` on the newer `le448-kp1536` Salamander base, because that is the only challenger that met the near-tie plus safety-improvement discovery bar.
