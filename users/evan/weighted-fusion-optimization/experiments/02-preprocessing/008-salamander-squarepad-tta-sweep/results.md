# Results: 008-salamander-squarepad-tta-sweep

**Status**: `valid`
**Date Completed**: 2026-03-14
**Author**: Codex
**Decision Impact**: adopt `tta-vflip` as the current best-known Salamander setting among reviewed variants

## Summary

The original discovery sweep (`27997`) found `tta-vflip` as the best fold-0 Salamander result at `ari_selected=0.3647`, ahead of `tta-hflip` `0.3443`, `tta-hflip-vflip` `0.3375`, and `tta-off` `0.3051`.

The later fixed confirmation run (`28029` array plus `28030` compare) now validates the result across all five outer folds. `tta-vflip` has the best 5-fold mean ARI at `0.2821`, ahead of `tta-hflip` `0.2465` and `tta-off` `0.2321`, and it wins every fold individually. The earlier broken confirmation attempt (`28015` / `28016` / `28017`) is no longer the authoritative artifact set.

Practical conclusion: `tta-vflip` is no longer just a fold-0 scouting win. It is the strongest reviewed Salamander setting on disk with real 5-fold support.

## Compare Against

- Competition host baseline: `examples/animalclef-2026-baseline.py` uses MegaDescriptor + DBSCAN for `SalamanderID2025`; no directly comparable local-matching cross-validation artifact is stored in this workspace.
- Workspace baseline: `experiments/01-baseline/001-baseline-megadescriptor/results.md` reports Salamander `ari_selected=0.1870`.
- Previous best-known relevant stage: `007` now establishes `squarepad-body-aliked-ratio` as the best reviewed non-TTA local recipe with 5-fold mean `ari_selected=0.2459`. Within this raw-base TTA sweep, the direct no-TTA control is still `tta-off` at `0.2321`.

## Key Metrics

### Primary Metric

| Variant | Fold-0 ARI | 5-fold Mean ARI | Std ARI | Fold Wins | Delta vs `tta-off` mean | Notes |
|------|------------|-----------------|---------|-----------|-------------------------|-------|
| `tta-vflip` | `0.3647` | `0.2821` | `0.0640` | `5 / 5` | `+0.0499` | Best mean ARI and confirmed winner |
| `tta-hflip` | `0.3443` | `0.2465` | `0.0766` | `0 / 5` | `+0.0144` | Helps, but well behind `vflip` |
| `tta-off` | `0.3051` | `0.2321` | `0.0829` | `0 / 5` | `0.0000` | Reproduces the raw-ratio no-TTA branch from `007` |

### Secondary Metrics

| Variant | Mean Pairwise F1 | Mean BCubed F1 | Mean Singleton Rate | Mean Pred Clusters | Mean Seconds/Fold |
|------|------------------|----------------|---------------------|--------------------|-------------------|
| `tta-vflip` | `0.3004` | `0.5805` | `0.6882` | `45.6` | `2056.3` |
| `tta-hflip` | `0.2663` | `0.5643` | `0.7243` | `46.0` | `2070.7` |
| `tta-off` | `0.2528` | `0.5635` | `0.7235` | `46.6` | `1416.9` |

### Fold-by-Fold ARI

| Fold | TTA Off | TTA VFlip | TTA HFlip | Winner |
|------|---------|-----------|-----------|--------|
| `0` | `0.3051` | `0.3647` | `0.3443` | `tta-vflip` |
| `1` | `0.2311` | `0.2349` | `0.2138` | `tta-vflip` |
| `2` | `0.3162` | `0.3187` | `0.2967` | `tta-vflip` |
| `3` | `0.1925` | `0.2872` | `0.2319` | `tta-vflip` |
| `4` | `0.1158` | `0.2049` | `0.1458` | `tta-vflip` |

## Reproducibility

| Field | Value |
|------|-------|
| Base config path | `experiments/02-preprocessing/008-salamander-squarepad-tta-sweep/config.yaml` |
| Discovery generated configs | `experiments/02-preprocessing/008-salamander-squarepad-tta-sweep/artifacts/generated_configs/` |
| Fixed CV generated configs | `experiments/02-preprocessing/008-salamander-squarepad-tta-sweep/artifacts/cross_val/generated_configs/` |
| Winning generated config | `experiments/02-preprocessing/008-salamander-squarepad-tta-sweep/artifacts/generated_configs/tta-vflip.yaml` |
| Discovery output dir | `experiments/02-preprocessing/008-salamander-squarepad-tta-sweep/artifacts/tta-vflip` |
| Confirmation output dir | `experiments/02-preprocessing/008-salamander-squarepad-tta-sweep/artifacts/cross_val/tta-vflip` |
| Comparison bundle | `experiments/02-preprocessing/008-salamander-squarepad-tta-sweep/artifacts/cross_val/comparison_tta_cv_variants.json` and `.md` |
| Job ID(s) | discovery sweep `27997`; broken confirmation attempt `28015` / `28016_[0-2]` / `28017`; fixed confirmation `28029_[0-2]`; fixed compare `28030` |
| Dataset scope | `SalamanderID2025` only |
| Split strategy / folds | `identity_group_kfold`, outer folds `0..4`, nested tuning inner fold `0/3` per outer fold |
| Seed | `42` |

## Artifact Validity Checks

- Log health: the discovery run, fixed CV variant logs, and `compare-28030.log` show no `Traceback`, `ERROR`, or failed-run markers.
- Partial-dataset caveat: yes. Discovery outputs are Salamander-only debug submissions with missing benchmark rows intentionally backfilled as `cluster_error_0`.
- Cross-validation integrity: each fixed-CV variant has `cv_summary.json` with `n_folds_with_data=5` and explicit `fold_0` through `fold_4` output dirs.
- Reused outputs or stale artifacts: the earlier fold-0-only confirmation attempt is stale and should not be cited. The authoritative cross-validation evidence is the `28029` / `28030` artifact set.
- Search-space caveat: the fixed 5-fold rerun only covers `tta-off`, `tta-vflip`, and `tta-hflip`. `tta-hflip-vflip` remains discovery-only and body-base TTA remains untested.
- Trust level: high for the ranking among the reviewed raw-base TTA variants.

## Pipeline QA

- `tta-off` exactly matches the 5-fold mean from `007` raw ratio (`0.2321`), so the raw-base TTA branch is internally consistent.
- The first confirmation attempt was invalid because the Slurm export path passed `FOLDS=0,1,2,3,4` unsafely and the compare job OOM'd at `8G`. That issue is now superseded by the fixed `28029` / `28030` rerun.
- The compare report is intentionally concise. Use the per-variant `cv_summary.json` files for fold-level details rather than relying only on `comparison_tta_cv_variants.md`.

## Analysis

- TTA helps robustly on the reviewed raw-ratio base. `tta-vflip` improves mean ARI by `+0.0499` over `tta-off` and wins all five folds.
- `tta-hflip` also helps, but its gain over `tta-off` is much smaller and it never beats `tta-vflip`.
- The next unresolved question is whether the stronger non-TTA body-ratio base from `007` can improve further under `vflip` or `hflip`. That search has not been run yet.

## Knowledge Update

- Working-knowledge change required: yes
- If yes: update `docs/concepts/working-knowledge.md` so the Salamander species row and the TTA entry record `tta-vflip` as a 5-fold-confirmed current best-known setting, rather than a fold-0-only result with confirmation pending. Done in this task.

## Artifacts

- Discovery comparison: `experiments/02-preprocessing/008-salamander-squarepad-tta-sweep/artifacts/comparison_tta_variants.json`
- Fixed 5-fold comparison: `experiments/02-preprocessing/008-salamander-squarepad-tta-sweep/artifacts/cross_val/comparison_tta_cv_variants.json`
- Winning CV summary: `experiments/02-preprocessing/008-salamander-squarepad-tta-sweep/artifacts/cross_val/tta-vflip/cv_summary.json`
- Fixed launch manifest: `experiments/02-preprocessing/008-salamander-squarepad-tta-sweep/artifacts/cross_val/launch_manifest.json`
- Selected variants: `experiments/02-preprocessing/008-salamander-squarepad-tta-sweep/artifacts/cross_val/selected_variants.txt`

## Next Steps

- Use `artifacts/generated_configs/tta-vflip.yaml` as the current Salamander default for ARI-first follow-up work.
- Run the same TTA sweep on the `007` body-ratio base if the next goal is to see whether the best non-TTA recipe also benefits from `vflip`.
- Do not spend more time on raw-base `tta-hflip-vflip` unless there is a concrete reason to reopen it; it already lost on the discovery fold and was not prioritized in the fixed 5-fold rerun.
