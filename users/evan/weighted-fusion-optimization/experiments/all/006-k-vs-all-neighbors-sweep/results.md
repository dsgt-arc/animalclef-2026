# Results: 006-k-vs-all-neighbors-sweep

**Date Completed**: 2026-02-23  
**Author**: evan  
**SLURM Array Job**: `26594` (`0..5`)

## Summary

Increasing `k` beyond `b` materially helps Lynx and Salamander, but SeaTurtle prefers smaller `k` when `b=100`; the global best macro ARI is `b100-kall-mutual`, while the best balanced quality/cost point is `b100-k200-mutual`.

**Verdict**: **invariance hypothesis rejected** for this pipeline setup (`mutual_knn=true`, isotonic-calibrated similarities, tie-heavy score distributions).

## Per-Dataset ARI Table

| Setting | Lynx ARI | Salamander ARI | SeaTurtle ARI | Macro ARI (3 datasets) |
|---|---:|---:|---:|---:|
| b050-k050-mutual | 0.199002 | 0.292959 | 0.739007 | 0.410323 |
| b050-k200-mutual | 0.293648 | 0.359860 | 0.743127 | 0.465545 |
| b050-kall-mutual | 0.284689 | 0.351038 | 0.743136 | 0.459621 |
| b100-k100-mutual | 0.317940 | 0.361473 | 0.757707 | 0.479040 |
| b100-k200-mutual | 0.341815 | 0.374649 | 0.743127 | 0.486530 |
| b100-kall-mutual | 0.348877 | 0.384592 | 0.736384 | 0.489951 |

## Runtime And Cost

| Setting | Sum test-stage runtime (s) | Array walltime (s) | Array walltime (hh:mm:ss) |
|---|---:|---:|---:|
| b050-k050-mutual | 1455.3 | 11837 | 03:17:17 |
| b050-k200-mutual | 1733.7 | 12633 | 03:30:33 |
| b050-kall-mutual | 1671.8 | 25843 | 07:10:43 |
| b100-k100-mutual | 2015.9 | 9747 | 02:42:27 |
| b100-k200-mutual | 2501.8 | 14570 | 04:02:50 |
| b100-kall-mutual | 2274.1 | 30639 | 08:30:39 |

`k=all` roughly doubles walltime vs `k=200` despite similar test-stage sums, indicating most overhead is in calibration/validation graph construction and candidate-pair handling, not only test-stage local matching.

## Coverage and Runtime

| Setting | Dataset | Runtime (s) | #Clusters | #Singletons | test_knn_pairs | test_local_pairs | Pairwise Recall |
|---|---|---:|---:|---:|---:|---:|---:|
| b050-k050-mutual | LynxID2025 | 792.3 | 305 | 222 | 7347 | 7347 | 0.112990 |
| b050-k050-mutual | SalamanderID2025 | 268.0 | 616 | 578 | 2764 | 2764 | 0.173291 |
| b050-k050-mutual | SeaTurtleID2022 | 190.1 | 270 | 156 | 4114 | 4114 | 0.620879 |
| b050-k050-mutual | TexasHornedLizards | 204.9 | 271 | 268 | 3640 | 3640 | NA |
| b050-k200-mutual | LynxID2025 | 914.1 | 83 | 46 | 60206 | 12737 | 0.190623 |
| b050-k200-mutual | SalamanderID2025 | 384.8 | 556 | 480 | 31735 | 8036 | 0.225755 |
| b050-k200-mutual | SeaTurtleID2022 | 227.6 | 266 | 140 | 30425 | 6364 | 0.626374 |
| b050-k200-mutual | TexasHornedLizards | 207.2 | 271 | 268 | 22459 | 3640 | NA |
| b050-kall-mutual | LynxID2025 | 895.1 | 143 | 53 | 446985 | 13380 | 0.189085 |
| b050-kall-mutual | SalamanderID2025 | 363.4 | 577 | 494 | 237016 | 8119 | 0.219396 |
| b050-kall-mutual | SeaTurtleID2022 | 221.4 | 227 | 96 | 124750 | 6931 | 0.678571 |
| b050-kall-mutual | TexasHornedLizards | 191.9 | 271 | 268 | 37401 | 3640 | NA |
| b100-k100-mutual | LynxID2025 | 1037.0 | 223 | 132 | 23885 | 23885 | 0.198309 |
| b100-k100-mutual | SalamanderID2025 | 427.7 | 584 | 523 | 12077 | 12077 | 0.227345 |
| b100-k100-mutual | SeaTurtleID2022 | 273.2 | 262 | 131 | 10763 | 10763 | 0.620879 |
| b100-k100-mutual | TexasHornedLizards | 278.0 | 271 | 268 | 8744 | 8744 | NA |
| b100-k200-mutual | LynxID2025 | 1250.2 | 87 | 56 | 60206 | 27885 | 0.217525 |
| b100-k200-mutual | SalamanderID2025 | 585.7 | 573 | 510 | 31735 | 17321 | 0.235294 |
| b100-k200-mutual | SeaTurtleID2022 | 349.8 | 266 | 140 | 30425 | 12448 | 0.626374 |
| b100-k200-mutual | TexasHornedLizards | 316.1 | 271 | 268 | 22459 | 8741 | NA |
| b100-kall-mutual | LynxID2025 | 1143.0 | 90 | 32 | 446985 | 28290 | 0.245965 |
| b100-kall-mutual | SalamanderID2025 | 526.8 | 512 | 400 | 237016 | 18255 | 0.248013 |
| b100-kall-mutual | SeaTurtleID2022 | 329.1 | 253 | 118 | 124750 | 14819 | 0.631868 |
| b100-kall-mutual | TexasHornedLizards | 275.2 | 271 | 268 | 37401 | 8744 | NA |

## Invariance Checks

### Fixed `b`, compare `k=200` vs `k=all`

| Fixed b | Dataset | Local pairs k=200 | Local pairs k=all | Delta | Delta % | ARI k=200 | ARI k=all | ARI Delta |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| b=50 | LynxID2025 | 12737 | 13380 | +643 | +5.05% | 0.293648 | 0.284689 | -0.008959 |
| b=50 | SalamanderID2025 | 8036 | 8119 | +83 | +1.03% | 0.359860 | 0.351038 | -0.008822 |
| b=50 | SeaTurtleID2022 | 6364 | 6931 | +567 | +8.91% | 0.743127 | 0.743136 | +0.000009 |
| b=50 | TexasHornedLizards | 3640 | 3640 | +0 | +0.00% | NA | NA | NA |
| b=100 | LynxID2025 | 27885 | 28290 | +405 | +1.45% | 0.341815 | 0.348877 | +0.007062 |
| b=100 | SalamanderID2025 | 17321 | 18255 | +934 | +5.39% | 0.374649 | 0.384592 | +0.009943 |
| b=100 | SeaTurtleID2022 | 12448 | 14819 | +2371 | +19.05% | 0.743127 | 0.736384 | -0.006743 |
| b=100 | TexasHornedLizards | 8741 | 8744 | +3 | +0.03% | NA | NA | NA |

The local shortlist is **not invariant** when increasing `k` from 200 to all.

### Why the invariance hypothesis failed

Artifact-level check of saved `test_knn_indices.npy`/`test_knn_scores.npy` shows that top-`b` neighbor identity changes strongly between `k=200` and `k=all` in tied-score regimes:

| Fixed b | Dataset | Top-b set match rate (k200 vs kall) | Top-b ordered match rate | Tie rate at b/b+1 in kall |
|---|---|---:|---:|---:|
| b=50 | LynxID2025 | 0.133 | 0.051 | 0.952 |
| b=50 | SalamanderID2025 | 0.006 | 0.000 | 0.988 |
| b=50 | SeaTurtleID2022 | 0.182 | 0.000 | 0.924 |
| b=50 | TexasHornedLizards | 0.993 | 0.464 | 0.000 |
| b=100 | LynxID2025 | 0.111 | 0.002 | 0.946 |
| b=100 | SalamanderID2025 | 0.006 | 0.000 | 0.984 |
| b=100 | SeaTurtleID2022 | 0.056 | 0.000 | 0.968 |
| b=100 | TexasHornedLizards | 0.953 | 0.109 | 0.000 |

This is consistent with `build_knn_from_similarity` + `top_b_from_knn` in `src/animalclef_pipeline/retrieval.py`: when many scores are tied near rank `b`, `argpartition` at different `k` values can expose different tied candidates before final sorting.

## Dataset-Level Interpretation

### LynxID2025

- Strong gain from larger neighborhood coverage.
- Best ARI: `b100-kall-mutual` (0.348877), with `b100-k200-mutual` very close (0.341815) at lower walltime.
- `b=50` is clearly under-connected (ARI 0.199002 at `k=50`).

### SalamanderID2025

- Best ARI: `b100-kall-mutual` (0.384592).
- Large cluster fragmentation remains in all settings (512-616 clusters over 689 test images, 400-578 singletons), indicating persistent under-merging.
- Pairwise recall improves monotonically with larger `k`/`b`, but remains low overall (0.173 to 0.248).

### SeaTurtleID2022

- Best ARI is **not** at largest `k`; best is `b100-k100-mutual` (0.757707).
- Increasing `k` to 200/all at `b=100` hurts ARI (0.743127, 0.736384), likely due over-connection despite recall gains.

### TexasHornedLizards

- No local train/calibration split (`n_train=0`), so local calibrators are unavailable and skipped.
- No validation ARI; cluster counts are nearly constant (271 clusters, 268 singletons).

## Code/Artifact Sanity Notes

- No run crashed; all six configs completed and wrote `summary.json` and `submission.csv`.
- The observed non-invariance is behaviorally expected from current retrieval implementation under heavy score ties, not an artifact corruption.
- Relevant logic path:
  - `src/animalclef_pipeline/retrieval.py` (`build_knn_from_similarity`, `top_b_from_knn`, `build_pairs_from_knn`)
  - `src/animalclef_pipeline/main.py` (test KNN graph + top-`b` shortlist + pair counting)

## Recommendation

For this sweep’s objective and current single-seed evidence:

1. **Balanced default**: `b100-k200-mutual` (near-best macro ARI with substantially lower walltime than `k=all`).
2. **Max-quality candidate**: `b100-kall-mutual` (best macro ARI, but very high walltime and SeaTurtle regression risk).
3. If you want strict fixed-`b` invariance across `k`, retrieval tie-handling needs a deterministic global rank policy across all neighbors, not per-`k` partial selection.

## Artifacts

| Type | Location |
|---|---|
| Proposal | `experiments/all/006-k-vs-all-neighbors-sweep/proposal.md` |
| Sweep configs | `experiments/all/006-k-vs-all-neighbors-sweep/configs/*.yaml` |
| Per-run outputs | `experiments/all/006-k-vs-all-neighbors-sweep/artifacts/b*-k*-mutual/` |
| Per-run logs | `experiments/all/006-k-vs-all-neighbors-sweep/artifacts/b*-k*-mutual/run-*.log` |
| SLURM logs | `experiments/all/006-k-vs-all-neighbors-sweep/artifacts/slurm-26594_*.{out,err}` |

## Next Steps

- [ ] Re-run `b100-k200-mutual` and `b100-kall-mutual` with additional seeds for robustness.
- [ ] Add a retrieval tie-stability ablation (global deterministic top-`b` under ties) to isolate ranking instability effects.
- [ ] Run a Salamander-focused threshold/regularization sweep to reduce singleton-heavy fragmentation without collapsing precision.
