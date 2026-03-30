# Results: 006-salamander-aliked-body-score-ablation

**Status**: `valid`
**Date Completed**: 2026-03-12
**Author**: Codex
**Decision Impact**: keep `match_ratio` for Salamander ALIKED sweeps; do not adopt body masking on the raw base

## Summary

The corrected rerun completed all four intended variants after fixing the body-masking bug that had invalidated the earlier artifact set.

`raw-ratio` is the best ARI result on this raw Salamander base at `ari_selected=0.1923`, narrowly ahead of `body-ratio` `0.1896` and both count variants `0.1870`. `match_ratio` helps on both raw and body channels, but the gain is small and body masking does not beat raw on ARI in this fold-0 setup.

Body masking still improves ALIKED pair-benchmark quality and yields a safer test cluster profile. `body-ratio` reaches `roc_auc=0.6235`, `pr_auc=0.7091`, and `largest_cluster_share_test=0.0305` versus `raw-ratio` `0.6208`, `0.6853`, and `0.0653`. Because this workspace is ARI-first, those secondary gains do not change the selection.

## Compare Against

- Competition host baseline: `examples/animalclef-2026-baseline.py` uses MegaDescriptor + DBSCAN for `SalamanderID2025`; no directly comparable local-matching validation artifact is stored in this workspace.
- Workspace baseline: `experiments/01-baseline/001-baseline-megadescriptor/results.md` reports Salamander `ari_selected=0.1870`.
- Previous best-known relevant stage: none. The earlier 2026-03-11 `006` artifact set was invalidated because body masking was applied after ALIKED extraction.

## Key Metrics

### Primary Metric

| Variant | ARI | Delta vs workspace baseline | Notes |
|------|-----|------------------------------|-------|
| `raw-ratio` | `0.1923` | `+0.0053` | Best ARI in this sweep |
| `body-ratio` | `0.1896` | `+0.0026` | Runner-up; safer cluster shape |
| `raw-count` | `0.1870` | `0.0000` | Matches workspace baseline |
| `body-count` | `0.1870` | `0.0000` | Matches workspace baseline |

### Secondary Metrics

| Variant | Pairwise F1 | BCubed F1 | ALIKED ROC-AUC | ALIKED PR-AUC | Test Largest Cluster Share |
|------|-------------|-----------|----------------|---------------|----------------------------|
| `raw-ratio` | `0.2000` | `0.5742` | `0.6208` | `0.6853` | `0.0653` |
| `body-ratio` | `0.1980` | `0.5715` | `0.6235` | `0.7091` | `0.0305` |
| `raw-count` | `0.1961` | `0.5706` | `0.6195` | `0.6850` | `0.0697` |
| `body-count` | `0.1961` | `0.5706` | `0.6219` | `0.7004` | `0.0755` |

## Reproducibility

| Field | Value |
|------|-------|
| Base config path | `experiments/02-preprocessing/006-salamander-aliked-body-score-ablation/config.yaml` |
| Variant config paths | `experiments/02-preprocessing/006-salamander-aliked-body-score-ablation/configs/raw-count.yaml`, `configs/raw-ratio.yaml`, `configs/body-count.yaml`, base `config.yaml` for `body-ratio` |
| Winning config | `experiments/02-preprocessing/006-salamander-aliked-body-score-ablation/configs/raw-ratio.yaml` |
| Output dir | `experiments/02-preprocessing/006-salamander-aliked-body-score-ablation/artifacts/raw-ratio` |
| Registry path | `experiments/02-preprocessing/006-salamander-aliked-body-score-ablation/artifacts/experiment_registry.jsonl` |
| Comparison bundle | `experiments/02-preprocessing/006-salamander-aliked-body-score-ablation/artifacts/comparison_aliked_body_score_variants.json` and `.md` |
| Job ID(s) | `27971` |
| Dataset scope | `SalamanderID2025` only |
| Split strategy / fold | `identity_group_kfold`, outer fold `0/5`, nested tuning inner fold `0/3` |
| Seed | `42` |

## Artifact Validity Checks

- Log health: `slurm-27971.out`, `slurm-27971.err`, and `artifacts/run-27971.log` show no `Traceback`, `ERROR`, or failed-run markers.
- Partial-dataset caveat: yes. These are Salamander-only debug runs; missing benchmark rows in `submission.csv` are intentionally backfilled as `cluster_error_0`.
- Submission / summary integrity: all four variants wrote `summary.json`, `submission.csv`, baseline comparison files, pair-benchmark outputs, and the aggregate comparison bundle.
- Reused outputs or stale artifacts: the invalid pre-fix artifacts were removed before rerun. The current artifact tree is the corrected run.
- Trust level: high for the recorded fold-0 ranking; medium for default promotion because this experiment is single-fold and later square-pad experiments provide stronger evidence.

## Pipeline QA

- Body-masked ALIKED is much slower in pair benchmark than the raw channel. Matcher runtime is about `414-416s` for body versus `16-25s` for raw on the fixed pair set.
- Pair-benchmark quality does not align with clustering selection here. Body masking improves `roc_auc` and `pr_auc`, but raw ratio remains the ARI winner.
- This experiment is useful mostly as directional evidence. `007` and `008` are the stronger decision points because they move to the better square-pad base and later add full outer-fold confirmation.

## Analysis

- `match_ratio` is the right score mode to carry forward for Salamander ALIKED work. It improves ARI on both raw and body channels relative to raw match count.
- Body masking is not the ARI winner on the raw base. The best body variant trails the best raw variant by `0.0027` ARI.
- The main durable takeaway is not "body beats raw"; it is "count scoring is weak, and ratio scoring is the only part worth promoting into later sweeps."

## Knowledge Update

- Working-knowledge change required: no direct update from `006` alone
- Why: the raw-base signal is real but weak, and later `007` / `008` runs are the correct place to set workspace defaults. `006` remains supporting evidence that `match_ratio` is preferable to count scoring for Salamander ALIKED.

## Artifacts

- Aggregate comparison: `experiments/02-preprocessing/006-salamander-aliked-body-score-ablation/artifacts/comparison_aliked_body_score_variants.json`
- Winner summary: `experiments/02-preprocessing/006-salamander-aliked-body-score-ablation/artifacts/raw-ratio/summary.json`
- Winner diagnostics: `experiments/02-preprocessing/006-salamander-aliked-body-score-ablation/artifacts/raw-ratio/SalamanderID2025/diagnostics.json`
- Pair benchmark: `experiments/02-preprocessing/006-salamander-aliked-body-score-ablation/artifacts/raw-ratio/pair_benchmark/pair_benchmark_summary.json`
- Logs: `experiments/02-preprocessing/006-salamander-aliked-body-score-ablation/artifacts/run-27971.log`, `slurm-27971.out`, `slurm-27971.err`

## Next Steps

- Stop spending time on `matches` scoring for Salamander ALIKED unless a later matcher-specific change justifies re-checking it.
- Carry only the ratio-scoring signal into higher-value Salamander runs on the square-pad base.
- Prefer `007` and `008` when making current default decisions; use `006` only as supporting context.
