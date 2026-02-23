# Results: 009-global-ensemble-sweep

**Date Completed**: 2026-02-21
**Author**: evan

## Summary

No. In this setup, `miewid-msv3` alone was best; `mega-only` and `miew+mega` both underperformed on ARI and pairwise metrics.

**Verdict**: rejected

## Sweep Table

| Setting | Global Models | Runtime (s) | ARI | Pairwise F1 | Pairwise Recall | B-cubed F1 | #Clusters | #Singletons | Notes |
|---------|----------------|-------------|-----|-------------|------------------|------------|-----------|-------------|-------|
| miew-only | miewid-msv3 | 906 | 0.3771 | 0.3775 | 0.2393 | 0.8611 | 611 | 557 | best overall |
| mega-only | megadescriptor-l-384 | 1065 | 0.2788 | 0.2793 | 0.1786 | 0.8352 | 611 | 544 | weak primary model for this setup |
| miew-mega | miewid-msv3 + megadescriptor-l-384 | 1107 | 0.3454 | 0.3459 | 0.2286 | 0.8492 | 584 | 513 | fewer singletons, lower ARI |

## Analysis

Global-model diversity did not help quality in this experiment:

- `miew-only` remains the strongest ARI/F1 performer.
- `miew+mega` reduces singleton count (`557` -> `513`) but loses ARI (`-0.0317`), indicating more merges but noisier cluster assignments.
- `mega-only` is clearly weaker on all key quality metrics.

Recommendation:

- Keep `miewid-msv3` as primary global default for salamanders.
- Do not enable `miew+mega` by default unless the objective is specifically to lower singleton count and ARI loss is acceptable.

## Artifacts

| Type | Location |
|------|----------|
| Logs | `experiments/salamander/009-global-ensemble-sweep/artifacts/slurm-*.out` |
| Run outputs | `experiments/salamander/009-global-ensemble-sweep/artifacts/*` |
| Job IDs | `26417_0` (`miew-only`), `26417_1` (`mega-only`), `26417_2` (`miew-mega`) |
