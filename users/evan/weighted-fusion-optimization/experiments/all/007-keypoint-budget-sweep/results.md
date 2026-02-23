# Results: 007-keypoint-budget-sweep

**Date Completed**: 2026-02-23  
**Author**: evan  
**SLURM Array Job**: `26630` (`0..8`)

## Summary

Across completed runs (6/9), increasing local keypoint budget from `512` to `1024` improved overall quality, but the high-budget `local_max_kp=2048` region is incomplete because all three `lg2048-*` jobs were cancelled at `2026-02-23T10:39:43` before full completion.

Best complete macro ARI (Lynx+Salamander+SeaTurtle) is `lg1024-k1024` at **0.507378**, only **+0.000707** above baseline `lg1024-k2048` (**0.506671**). Salamander best ARI remains baseline `lg1024-k2048` (**0.411732**).

**Verdict**: **inconclusive** (small deltas near baseline and incomplete evidence for `local_max_kp=2048`).

## Run Completion / Coverage

| Setting | Array task | Run log | Status | Start time | End/Cancel time | Completed datasets |
|---|---:|---|---|---|---|---:|
| lg0512-k1024 | 0 | `run-26631.log` | completed | Sun Feb 22 23:42:13 EST 2026 | Mon Feb 23 05:47:21 EST 2026 | 4 |
| lg0512-k2048 | 1 | `run-26632.log` | completed | Sun Feb 22 23:42:13 EST 2026 | Mon Feb 23 06:39:48 EST 2026 | 4 |
| lg0512-k4096 | 2 | `run-26633.log` | completed | Sun Feb 22 23:42:13 EST 2026 | Mon Feb 23 05:43:59 EST 2026 | 4 |
| lg1024-k1024 | 3 | `run-26634.log` | completed | Sun Feb 22 23:42:13 EST 2026 | Mon Feb 23 07:00:21 EST 2026 | 4 |
| lg1024-k2048 | 4 | `run-26636.log` | completed | Sun Feb 22 23:43:07 EST 2026 | Mon Feb 23 06:53:06 EST 2026 | 4 |
| lg1024-k4096 | 5 | `run-26645.log` | completed | Mon Feb 23 00:24:04 EST 2026 | Mon Feb 23 07:20:09 EST 2026 | 4 |
| lg2048-k1024 | 6 | `run-26647.log` | cancelled | Mon Feb 23 01:15:14 EST 2026 | 2026-02-23T10:39:43 | 2 |
| lg2048-k2048 | 7 | `run-26651.log` | cancelled | Mon Feb 23 03:41:24 EST 2026 | 2026-02-23T10:39:43 | 2 |
| lg2048-k4096 | 8 | `run-26630.log` | cancelled | Mon Feb 23 04:09:27 EST 2026 | 2026-02-23T10:39:43 | 2 |

## Per-Dataset ARI Table

| Setting | Lynx ARI | Salamander ARI | SeaTurtle ARI | Macro ARI (available) | Notes |
|---|---:|---:|---:|---:|---|
| lg0512-k1024 | 0.352565 | 0.390097 | 0.724703 | 0.489122 |  |
| lg0512-k2048 | 0.348085 | 0.397381 | 0.736937 | 0.494135 |  |
| lg0512-k4096 | 0.341324 | 0.395480 | 0.724703 | 0.487169 |  |
| lg1024-k1024 | 0.376161 | 0.400182 | 0.745791 | 0.507378 |  |
| lg1024-k2048 | 0.371345 | 0.411732 | 0.736937 | 0.506671 | baseline |
| lg1024-k4096 | 0.372588 | 0.405296 | 0.743127 | 0.507004 |  |
| lg2048-k1024 | 0.342069 | 0.398322 | 0.754100* | 0.498163 | cancelled before SeaTurtle test/Texas |
| lg2048-k2048 | 0.353774 | 0.403295 | NA | 0.378534 | cancelled before SeaTurtle validation |
| lg2048-k4096 | 0.329093 | 0.395481 | NA | 0.362287 | cancelled during SeaTurtle calibration |

`*` SeaTurtle ARI for `lg2048-k1024` is from completed validation logs only; no `summary.json` or SeaTurtle test artifacts were produced.

## Complete-Run Ranking (6 fully completed settings)

| Rank | Setting | Macro ARI (Lynx+Salamander+SeaTurtle) | Delta vs baseline (`lg1024-k2048`) |
|---:|---|---:|---:|
| 1 | lg1024-k1024 | 0.507378 | +0.000707 |
| 2 | lg1024-k4096 | 0.507004 | +0.000333 |
| 3 | lg1024-k2048 | 0.506671 | +0.000000 |
| 4 | lg0512-k2048 | 0.494135 | -0.012536 |
| 5 | lg0512-k1024 | 0.489122 | -0.017549 |
| 6 | lg0512-k4096 | 0.487169 | -0.019502 |

## Salamander Fragmentation / Under-Merging

| Setting | ARI | Pairwise F1 | alpha | threshold | #Clusters | #Singletons | Singleton rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| lg0512-k1024 | 0.390097 | 0.391198 | 0.9500 | 0.275 | 582 | 522 | 0.758 |
| lg0512-k2048 | 0.397381 | 0.398577 | 0.8163 | 0.275 | 556 | 483 | 0.701 |
| lg0512-k4096 | 0.395480 | 0.396675 | 0.7918 | 0.275 | 560 | 484 | 0.702 |
| lg1024-k1024 | 0.400182 | 0.401408 | 0.7350 | 0.275 | 540 | 456 | 0.662 |
| lg1024-k2048 | 0.411732 | 0.412776 | 0.7967 | 0.300 | 566 | 497 | 0.721 |
| lg1024-k4096 | 0.405296 | 0.406365 | 0.7326 | 0.300 | 553 | 473 | 0.687 |
| lg2048-k1024 | 0.398322 | 0.399527 | 0.9500 | 0.250 | 564 | 494 | 0.717 |
| lg2048-k2048 | 0.403295 | 0.404385 | 0.7350 | 0.300 | 573 | 508 | 0.737 |
| lg2048-k4096 | 0.395481 | 0.396655 | 0.9500 | 0.300 | 561 | 491 | 0.713 |

Pairwise precision on Salamander stays high (~0.77-0.91), but pairwise recall remains low (~0.25-0.27), matching the high singleton-heavy cluster counts.

## Runtime and Cost

### Walltime (completed runs)

| Setting | Walltime (s) | Walltime (hh:mm:ss) |
|---|---:|---:|
| lg0512-k1024 | 21908 | 06:05:08 |
| lg0512-k2048 | 25055 | 06:57:35 |
| lg0512-k4096 | 21706 | 06:01:46 |
| lg1024-k1024 | 26288 | 07:18:08 |
| lg1024-k2048 | 25799 | 07:09:59 |
| lg1024-k4096 | 24965 | 06:56:05 |

### Summed dataset runtime from diagnostics/log stage totals (completed runs)

| Setting | Sum runtime (s) | Delta vs baseline (s) | Delta vs baseline (%) |
|---|---:|---:|---:|
| lg0512-k1024 | 21837.7 | -3915.5 | -15.2% |
| lg0512-k2048 | 24984.1 | -769.1 | -3.0% |
| lg0512-k4096 | 21639.3 | -4113.9 | -16.0% |
| lg1024-k1024 | 26241.7 | +488.5 | +1.9% |
| lg1024-k2048 | 25753.2 | +0.0 | +0.0% |
| lg1024-k4096 | 24916.7 | -836.5 | -3.2% |

## Analysis

1. The sweep is controlled correctly: configs differ only in `local.local_max_kp` and `local.kornia_max_kp` (plus `experiment.name`/`logging.save_dir`).
2. `local_max_kp=512` is consistently weak across all three scored datasets.
3. `local_max_kp=1024` is the strongest fully-evaluated regime. It gives the best complete macro ARI, and baseline (`lg1024-k2048`) remains best on Salamander specifically.
4. `local_max_kp=2048` is currently not promotable. Even before cancellation, Lynx+Salamander macro is below baseline in all three `lg2048-*` settings, and runtime is much higher.
5. Why Salamander still has many clusters: this sweep did not fix under-merging. Even the best Salamander ARI run has 566 clusters / 497 singletons over 689 test images, with low pairwise recall.
6. No evidence of a pipeline crash/logic bug in completed runs. The three high-budget jobs were externally cancelled by SLURM, and logs show normal progress up to cancellation.

## Documentation Cross-Check (wildlife-tools / Kornia)

The interpretation above matches external API behavior:

- wildlife-tools feature extractors expose `max_num_keypoints` (default shown as 256), so increasing this directly increases candidate local features and matching workload.  
  Source: https://wildlifedatasets.github.io/wildlife-tools/reference_features/
- wildlife-tools similarity stack uses `MatchLightGlue(...)` as the local matcher backend (the same matcher family used here via wildlife-tools channels).  
  Source: https://wildlifedatasets.github.io/wildlife-tools/reference_similarity/
- wildlife-tools WildFusion examples show LightGlue matching and optional RANSAC-count pipelines, consistent with this project’s local matching structure.  
  Source: https://wildlifedatasets.github.io/wildlife-tools/wildfusion/
- Kornia local feature APIs expose feature-count controls (`KeyNetAffNetHardNet(num_features=...)`, `DISK.forward(..., n=...)`), so `kornia_max_kp` likewise changes local feature cardinality and compute.  
  Source: https://kornia.readthedocs.io/en/latest/feature.html

## Recommendation

1. Keep `local_max_kp=1024` as the active regime for now.
2. Keep `lg1024-k2048` as the conservative all-dataset default (best Salamander ARI and fully validated).
3. If global macro ARI is primary, `lg1024-k1024` is a valid alternative (+0.000707 macro on complete runs), but this is a very small margin.
4. Re-run the three `lg2048-*` cells to completion before making any decision on high-budget keypoints.

## Artifacts

| Type | Location |
|---|---|
| Proposal | `experiments/all/007-keypoint-budget-sweep/proposal.md` |
| Configs | `experiments/all/007-keypoint-budget-sweep/configs/*.yaml` |
| Per-run outputs | `experiments/all/007-keypoint-budget-sweep/artifacts/lg*/` |
| Per-run logs | `experiments/all/007-keypoint-budget-sweep/artifacts/lg*/run-*.log` |
| SLURM logs | `experiments/all/007-keypoint-budget-sweep/artifacts/slurm-26630_*.{out,err}` |

## Next Steps

- [ ] Re-run `lg2048-k1024`, `lg2048-k2048`, `lg2048-k4096` to completion (same seed) to close the missing 3/9 grid cells.
- [ ] Run at least one extra seed for `lg1024-k1024` and `lg1024-k2048` to test whether the +0.000707 macro gap is stable.
- [ ] If Salamander fragmentation is the priority, run a Salamander-only threshold/graph-connectivity sweep (keypoint budget alone did not solve under-merging).
