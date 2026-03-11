# A0 Baselines Overview

This folder contains two global-only A0 baseline runs:

- `001-baseline-megadescriptor`: MegaDescriptor (`megadescriptor-l-384`)
- `002-baseline-miew`: MIEW (`miewid-msv3`)

Shared setup:

- preprocessing: raw (`none`)
- retrieval graph: mutual kNN (`k=50`, `b=50`)
- clustering backend: connected components with tuned threshold
- tuning: inner CV threshold tuning (`data.nested_tuning=true`)
- local matching: disabled (`local.skip_matching=true`)
- calibration: disabled (`calibration.method=none`)

## Key Validation Results

### Per-dataset highlights

| Experiment | Dataset | ARI selected | Pairwise F1 | BCubed F1 | Threshold |
|---|---|---:|---:|---:|---:|
| 001 | LynxID2025 | 0.0589 | 0.2538 | 0.4952 | 0.70 |
| 001 | SalamanderID2025 | 0.1870 | 0.1961 | 0.5608 | 0.90 |
| 001 | SeaTurtleID2022 | 0.7389 | 0.7447 | 0.7824 | 0.75 |
| 002 | LynxID2025 | 0.1940 | 0.2359 | 0.3961 | 0.75 |
| 002 | SalamanderID2025 | 0.1747 | 0.1818 | 0.5576 | 0.90 |
| 002 | SeaTurtleID2022 | 0.5511 | 0.5586 | 0.6360 | 0.85 |

### Cross-dataset aggregates (datasets with validation labels)

| Experiment | Macro ARI | Weighted ARI | Macro Pairwise F1 | Weighted Pairwise F1 | Macro BCubed F1 | Weighted BCubed F1 |
|---|---:|---:|---:|---:|---:|---:|
| 001 | 0.3283 | 0.5350 | 0.3982 | 0.5649 | 0.6128 | 0.6988 |
| 002 | 0.3066 | 0.4253 | 0.3254 | 0.4369 | 0.5299 | 0.5893 |

## Practical Findings

- Treat `001-baseline-megadescriptor` as the stronger default baseline overall.
- `002-baseline-miew` helps Lynx ARI but introduces a large SeaTurtle regression and lowers weighted aggregate performance.
- `TexasHornedLizards` has no local train/val IDs; in both global-only baselines, test clustering collapses into a dominant giant component.
- Both runs are global-only and can over/under-connect depending on the tuned threshold; this is expected behavior of the current baseline design, not evidence of a pipeline bug by itself.

## CV -> LB Check (Kaggle)

- Date: `2026-03-01`
- Submitted file: `experiments/01-baseline/001-baseline-megadescriptor/artifacts/submission.csv`
- Kaggle description: `001-baseline-megadescriptor-a0 rerun with TexasHornedLizards (2026-03-01)`
- Kaggle status: `SubmissionStatus.COMPLETE`
- Kaggle public LB score: `0.13270`
- Local file check: `2409` rows total, `0` rows labeled `cluster_error_0`.

### CV -> LB Snapshot

| Experiment | Local CV Macro ARI | Local CV Weighted ARI | Kaggle Public LB |
|---|---:|---:|---:|
| 001-baseline-megadescriptor-a0 (rerun incl. Texas) | 0.3283 | 0.5350 | 0.13270 |

Interpretation:
- This gives a first valid CV -> LB anchor point for the A0 baseline.
- Absolute CV values are much higher than public LB, so calibration from local CV to LB should be treated as monotonic/relative rather than directly comparable in scale.

## Where To Read Full Details

- `experiments/01-baseline/001-baseline-megadescriptor/results.md`
- `experiments/01-baseline/002-baseline-miew/results.md`
- `experiments/01-baseline/*/artifacts/summary.json`
- `experiments/01-baseline/*/artifacts/<dataset>/diagnostics.json`
