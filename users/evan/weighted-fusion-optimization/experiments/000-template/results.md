# Results: 001-megadescriptor-tta-hflip-sweep

**Date Completed**: 2026-03-01
**Author**: evan

## Summary

MegaDescriptor TTA (`hflip`, `hflip+vflip`) was evaluated against the A0 global-only control (`tta-off`) for all four datasets. `hflip` gave a tiny ARI lift but degraded pairwise/BCubed quality and nearly doubled runtime; `hflip+vflip` regressed aggregate ARI and was the slowest by far.

**Verdict**: rejected (as new default)

## Observations

### Quantitative

Cross-dataset aggregates (validation-labeled datasets only: Lynx, Salamander, SeaTurtle):

| Setting | Runtime (s) | Runtime vs off | Macro ARI | Weighted ARI | Macro Pairwise F1 | Weighted Pairwise F1 | Macro BCubed F1 | Weighted BCubed F1 |
|--------|-------------:|---------------:|----------:|-------------:|------------------:|---------------------:|----------------:|-------------------:|
| tta-off | 132 | 1.00x | 0.3283 | 0.5350 | 0.3982 | 0.5649 | 0.6128 | 0.6988 |
| tta-hflip | 247 | 1.87x | 0.3307 (+0.0024) | 0.5392 (+0.0041) | 0.3401 (-0.0581) | 0.5465 (-0.0185) | 0.5413 (-0.0715) | 0.6744 (-0.0244) |
| tta-hflip-vflip | 476 | 3.61x | 0.3109 (-0.0174) | 0.5044 (-0.0306) | 0.3805 (-0.0177) | 0.5345 (-0.0304) | 0.6018 (-0.0110) | 0.6753 (-0.0235) |

Per-dataset ARI (validation):

| Setting | LynxID2025 | SalamanderID2025 | SeaTurtleID2022 |
|--------|-----------:|-----------------:|----------------:|
| tta-off | 0.0589 | 0.1870 | 0.7389 |
| tta-hflip | 0.0557 (-0.0033) | 0.1923 (+0.0053) | 0.7440 (+0.0051) |
| tta-hflip-vflip | 0.0333 (-0.0257) | 0.2096 (+0.0227) | 0.6899 (-0.0490) |

Salamander cluster fragmentation diagnostics:

| Setting | Val threshold | Val clusters | Val singleton rate | Test clusters | Test singletons | Test singleton rate | Largest test cluster |
|--------|---------------:|-------------:|-------------------:|--------------:|----------------:|--------------------:|--------------------:|
| tta-off | 0.90 | 52 | 0.8462 | 611 | 584 | 0.9558 | 33 |
| tta-hflip | 0.90 | 53 | 0.8491 | 618 | 593 | 0.9595 | 34 |
| tta-hflip-vflip | 0.90 | 52 | 0.8269 | 644 | 621 | 0.9643 | 13 |

### Qualitative

- `tta-off` reproduces `experiments/01-baseline/README.md` exactly on aggregate metrics (`Macro ARI=0.3283`, `Weighted ARI=0.5350`, etc.), so this sweep is anchored correctly to baseline.
- TTA increased view count from global channels `1 -> 2 -> 4`, and test global-similarity runtime scaled accordingly (roughly `~2x` then `~4x`).
- Salamander fragmentation stayed severe in all settings and worsened with `hflip+vflip` on test (more singleton-heavy clusters, much smaller largest component).

## Analysis

For Salamander, this behavior is consistent with a conservative global-only graph regime rather than a logging/artifact bug:

- Local matching is intentionally disabled (`local.skip_matching=true`), so no wildlife-tools/Kornia rescue edges are added.
- Validation cross-identity edge rate stays very high (`~0.967`) for Salamander across all TTA settings.
- Nested tuning keeps selecting `components_threshold=0.90`, which favors precision over connectivity.
- With high threshold plus no local channels, same-ID connectivity remains weak, producing many singleton/doubleton clusters.

Conclusion: TTA alone does not solve Salamander clustering fragmentation in this pipeline configuration, and `hflip+vflip` adds major compute cost for worse aggregate utility.

### Confounders

- Single outer CV fold (`cv_fold_index=0`) and single seed (`42`); no variance estimate across folds/seeds yet.
- Runtime numbers include per-task `uv` environment creation/bytecode compilation overhead, not pure model forward time.
- TexasHornedLizards has no local labeled train/val IDs, so ARI/F1 aggregates exclude Texas by design.

## Artifacts

| Type | Location |
|------|----------|
| Baseline reference used for cross-check | `experiments/01-baseline/README.md` |
| Sweep config files | `experiments/02-preprocessing/001-megadescriptor-tta-hflip-sweep/configs/{tta-off,tta-hflip,tta-hflip-vflip}.yaml` |
| Registry | `experiments/02-preprocessing/001-megadescriptor-tta-hflip-sweep/artifacts/experiment_registry.jsonl` |
| Per-run summaries | `experiments/02-preprocessing/001-megadescriptor-tta-hflip-sweep/artifacts/{tta-off,tta-hflip,tta-hflip-vflip}/summary.json` |
| Per-run cluster outputs | `experiments/02-preprocessing/001-megadescriptor-tta-hflip-sweep/artifacts/{tta-off,tta-hflip,tta-hflip-vflip}/*/clusters.csv` |
| SLURM logs | `experiments/02-preprocessing/001-megadescriptor-tta-hflip-sweep/artifacts/slurm-27246_{0,1,2}.{out,err}` |
| Job IDs observed in run logs | `27248` (`tta-off`), `27249` (`tta-hflip`), `27246` (`tta-hflip-vflip`) |

## Next Steps

- [ ] Keep `tta_hflip=false`, `tta_vflip=false` as the A0 default for MegaDescriptor global-only sweeps.
- [ ] Address Salamander fragmentation with retrieval/local/clustering changes (not TTA-only): raise candidate recall (`k`,`b`), re-enable selective local channels, and/or test less conservative connectivity objectives.
- [ ] Re-run best candidates with multi-fold CV for stability before promoting new defaults.

**Leads to**: follow-up experiments focused on Salamander connectivity (retrieval recall and local matching reintroduction) rather than additional global TTA expansion.
