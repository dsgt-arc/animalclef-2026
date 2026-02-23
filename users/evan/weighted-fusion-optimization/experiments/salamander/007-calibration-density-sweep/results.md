# Results: 007-calibration-density-sweep

**Date Completed**: 2026-02-21
**Author**: evan

## Summary

No clear quality improvement from denser calibration. Baseline calibration (`p08-c420`) remained best on ARI, while denser settings mainly changed cluster granularity and threshold behavior.

**Verdict**: inconclusive

## Sweep Table

| Setting | positive_pairs_per_id | calib_max_total | Runtime (s) | ARI | Pairwise F1 | Pairwise Recall | B-cubed F1 | #Clusters | #Singletons | Notes |
|---------|------------------------|-----------------|-------------|-----|-------------|------------------|------------|-----------|-------------|-------|
| p08-c420 | 8 | 420 | 1040 | 0.3974 | 0.3978 | 0.2571 | 0.8653 | 613 | 560 | baseline, best ARI |
| p16-c420 | 16 | 420 | 1074 | 0.3774 | 0.3780 | 0.2571 | 0.8506 | 574 | 487 | fewer singletons, lower ARI |
| p16-c600 | 16 | 600 | 1003 | 0.3310 | 0.3316 | 0.2258 | 0.8541 | 580 | 509 | quality drop with larger calib set |
| p24-c800 | 24 | 800 | 1175 | 0.3620 | 0.3625 | 0.2456 | 0.8969 | 581 | 509 | high B-cubed, weaker ARI/F1 |

## Analysis

Calibration density clearly changes behavior, but not in a consistently better direction:

- Increasing to `p16-c420` reduced singleton count substantially (`560` -> `487`) but reduced ARI (`-0.0200`).
- Larger calibration subsets (`c600`, `c800`) did not recover ARI and in one case dropped it strongly (`0.3310`).
- `p24-c800` produced the highest B-cubed F1 (`0.8969`) with middling pairwise/ARI, indicating a metric tradeoff rather than universal gain.

Potential issue to monitor:

- Calibration changes also shifted retrieval pair volumes and selected thresholds noticeably, suggesting the global calibration stage remains sensitive and may be over-influencing graph construction.

Recommendation:

- Keep `p08-c420` as the default for ARI-focused salamander runs.
- If reducing singleton rate is prioritized, test `p16-c420` in a separate branch and evaluate hidden-set behavior before adopting.

## Artifacts

| Type | Location |
|------|----------|
| Logs | `experiments/salamander/007-calibration-density-sweep/artifacts/slurm-*.out` |
| Run outputs | `experiments/salamander/007-calibration-density-sweep/artifacts/*` |
| Job IDs | `26416_0` (`p08-c420`), `26416_1` (`p16-c420`), `26416_2` (`p16-c600`), `26416_3` (`p24-c800`) |
