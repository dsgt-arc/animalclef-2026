# Results: 005-salamander-spot-baseline-comparison

**Status**: `valid`
**Date Completed**: 2026-03-12
**Author**: Codex
**Decision Impact**: do not pursue spot-masked local matching; treat body masking only as weak supporting evidence on the old raw-base pipeline

## Summary

The corrected March 12 rerun exists on disk and answers the original three-way question.

`body-masked-local` is the best variant in this experiment with validation `ari_selected=0.1384`, beating `raw-local-control` `0.1177` and `spot-masked-local` `0.1177`. Body masking also improves pair-benchmark quality for both ALIKED and KeyNet relative to raw, while spot masking degrades matcher quality and does not improve clustering ARI.

This result is valid for the old `sam3_masked_rgb` global base used here, but it is superseded for current default selection by the later square-pad experiments: `007` and `008` are the right decision points now. The useful durable takeaway from `005` is narrow: spot-only masking is not worth pursuing, and body masking was directionally better than raw on the older base.

## Compare Against

- Competition host baseline: `examples/animalclef-2026-baseline.py` uses MegaDescriptor + DBSCAN for `SalamanderID2025`; no directly comparable masked-local validation artifact is stored in this workspace.
- Workspace baseline: `experiments/01-baseline/001-baseline-megadescriptor/results.md` reports Salamander `ari_selected=0.1870`.
- Current best-known relevant stage: `experiments/02-preprocessing/007-salamander-squarepad-local-ari-search/results.md` and `experiments/02-preprocessing/008-salamander-squarepad-tta-sweep/results.md` are materially stronger and use the later `sam3_masked_rgb_square_pad` base.

## Key Metrics

### Primary Metric

| Variant | ARI | Delta vs raw | Delta vs workspace baseline | Notes |
|------|-----|---------------|-----------------------------|-------|
| `body-masked-local` | `0.1384` | `+0.0208` | `-0.0486` | Best result in this experiment |
| `raw-local-control` | `0.1177` | `0.0000` | `-0.0693` | Baseline local-control branch |
| `spot-masked-local` | `0.1177` | `0.0000` | `-0.0693` | No ARI gain over raw |

### Secondary Metrics

| Variant | Pairwise F1 | BCubed F1 | ALIKED ROC-AUC | ALIKED PR-AUC | KeyNet ROC-AUC | KeyNet PR-AUC | Largest Cluster Share Test |
|------|-------------|-----------|----------------|---------------|----------------|---------------|----------------------------|
| `body-masked-local` | `0.1443` | `0.5337` | `0.6219` | `0.7004` | `0.4950` | `0.5004` | `0.0421` |
| `raw-local-control` | `0.1237` | `0.5245` | `0.6195` | `0.6850` | `0.4612` | `0.4741` | `0.0392` |
| `spot-masked-local` | `0.1237` | `0.5245` | `0.5964` | `0.6723` | `0.4092` | `0.4616` | `0.0566` |

## Reproducibility

| Field | Value |
|------|-------|
| Base config path | `experiments/02-preprocessing/005-salamander-spot-baseline-comparison/config.yaml` |
| Variant config paths | `configs/raw-local-control.yaml`, base `config.yaml` for body, `configs/spot-masked-local.yaml` |
| Winning config | `experiments/02-preprocessing/005-salamander-spot-baseline-comparison/config.yaml` |
| Output dir | `experiments/02-preprocessing/005-salamander-spot-baseline-comparison/artifacts/body-masked-local` |
| Registry path | `experiments/02-preprocessing/005-salamander-spot-baseline-comparison/artifacts/experiment_registry.jsonl` |
| Comparison bundle | `experiments/02-preprocessing/005-salamander-spot-baseline-comparison/artifacts/comparison_local_mask_variants.json` and `.md` |
| Job ID(s) | `27989` |
| Dataset scope | `SalamanderID2025` only |
| Split strategy / fold | `identity_group_kfold`, outer fold `0/5`, nested tuning inner fold `0/3` |
| Seed | `42` |

## Artifact Validity Checks

- Log health: `slurm-27989.out`, `slurm-27989.err`, and `artifacts/run-27989.log` show no `Traceback`, `ERROR`, or failed-run markers.
- Partial-dataset caveat: yes. These are Salamander-only debug runs; missing benchmark rows in `submission.csv` are intentionally backfilled as `cluster_error_0`.
- Submission / summary integrity: all three variants wrote `summary.json`, `submission.csv`, baseline comparisons, pair-benchmark outputs, and visual diagnostic folders. The aggregate comparison bundle is present.
- Status bundle: no `_status/` directory is present under the retained artifact tree, so review confidence here comes from the logs plus the generated summaries rather than the newer status-contract bundle.
- Trust level: high for the narrow three-way comparison on the old base; low for default selection because all variants remain far below later Salamander results.

## Pipeline QA

- This experiment uses the older global setup `preprocessing.multiview_modes: ["sam3_masked_rgb"]`, not the later `sam3_masked_rgb_square_pad` base used by `007` and `008`.
- All three variants keep `match_score_mode=matches`, which later `006` showed is weaker than `match_ratio` for Salamander ALIKED work.
- Body and spot variants both mask ALIKED and Kornia channels before extraction in this corrected rerun, so the masked-local comparison itself is now valid.

## Analysis

- Body masking helped modestly on this older pipeline. It improves ARI by `+0.0208` over raw and improves pair-benchmark AUCs for both local matchers.
- Spot-only masking is a dead branch. It provides no ARI gain over raw and degrades both ALIKED and KeyNet pair-benchmark quality.
- Even the best `005` variant is not competitive with the workspace Salamander baseline, let alone the later square-pad results. That means `005` should stay as historical/supporting evidence, not as a branch to optimize further.

## Knowledge Update

- Working-knowledge change required: no
- Why: the current Salamander defaults are already determined by stronger `007` / `008` evidence. `005` only adds supporting context that spot-only masking should not be revived.

## Artifacts

- Aggregate comparison: `experiments/02-preprocessing/005-salamander-spot-baseline-comparison/artifacts/comparison_local_mask_variants.json`
- Winner summary: `experiments/02-preprocessing/005-salamander-spot-baseline-comparison/artifacts/body-masked-local/summary.json`
- Winner diagnostics: `experiments/02-preprocessing/005-salamander-spot-baseline-comparison/artifacts/body_vs_raw_visual_diagnostics/summary.json`
- Pair benchmark: `experiments/02-preprocessing/005-salamander-spot-baseline-comparison/artifacts/body-masked-local/pair_benchmark/pair_benchmark_summary.json`
- Logs: `experiments/02-preprocessing/005-salamander-spot-baseline-comparison/artifacts/run-27989.log`, `slurm-27989.out`, `slurm-27989.err`

## Next Steps

- Do not rerun `005`.
- Keep `body-masked-local` only as supporting evidence that masking can help on older Salamander setups.
- Treat `spot-masked-local` as closed unless a later geometry-specific experiment gives a new reason to revisit spot-only evidence.
