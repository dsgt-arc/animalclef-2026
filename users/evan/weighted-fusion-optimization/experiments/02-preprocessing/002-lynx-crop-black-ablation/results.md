# Results: 002-lynx-crop-black-ablation

**Date Completed**: 2026-03-01 (UTC, latest registry timestamp `2026-03-01T21:07:13.047503+00:00`)
**Author**: evan

## Summary

Rerun includes five settings:
- `control-raw`
- `lynx-crop-black`
- `lynx-crop-black-tta-hflip`
- `lynx-crop-black-tta-vflip`
- `lynx-crop-black-tta-hflip-vflip`

Main findings:
- `crop_black` still improves Lynx ARI (`+0.0594` vs control), but materially drops Lynx Pairwise/BCubed F1.
- Among TTA variants, `hflip` is best on Lynx validation (`ARI=0.1488`, `Pairwise F1=0.1768`, `BCubed F1=0.3505`), improving over `crop_black` alone.
- In this rerun, `vflip` and `hflip+vflip` have identical Lynx validation metrics to `crop_black` (no validation gain).
- Weighted cross-dataset metrics are only comparable for `control-raw` and `lynx-crop-black` because latest TTA runs are Lynx-only.

**Verdict**: keep `control-raw` as full-dataset default. If optimizing Lynx-only behavior, `crop_black + hflip` is the strongest variant in this sweep.

## Sweep Table

| Setting | Dataset Scope | Global Views | Runtime (s) | Lynx ARI | Lynx Pairwise F1 | Lynx BCubed F1 | Lynx test clusters | Lynx test singletons | Largest cluster share | Weighted ARI | Weighted Pairwise F1 | Weighted BCubed F1 | Notes |
|---------|----------------|--------------|-------------|----------|------------------|----------------|--------------------|----------------------|-----------------------|--------------|----------------------|--------------------|-------|
| control-raw | all datasets | 1 | 68 | 0.0589 | 0.2538 | 0.4952 | 32 | 28 | 0.9641 | 0.5350 | 0.5649 | 0.6988 | baseline |
| lynx-crop-black | all datasets | 1 | 89 | 0.1183 | 0.1379 | 0.3235 | 255 | 235 | 0.7030 | 0.5424 | 0.5506 | 0.6776 | ARI up, F1 down |
| lynx-crop-black-tta-hflip | Lynx only | 2 | 77 | 0.1488 | 0.1768 | 0.3505 | 231 | 217 | 0.7378 | n/a | n/a | n/a | best Lynx validation in this rerun |
| lynx-crop-black-tta-vflip | Lynx only | 2 | 78 | 0.1183 | 0.1379 | 0.3235 | 196 | 181 | 0.7727 | n/a | n/a | n/a | no Lynx val gain vs crop-black |
| lynx-crop-black-tta-hflip-vflip | Lynx only | 4 | 134 | 0.1183 | 0.1379 | 0.3235 | 174 | 159 | 0.8013 | n/a | n/a | n/a | no Lynx val gain vs crop-black |

Runtime is wall-clock from latest `run-*.log` first and last timestamp per setting.

## Quantitative Deltas

`lynx-crop-black - control-raw`:
- Lynx ARI: `+0.0594`
- Lynx Pairwise F1: `-0.1159`
- Lynx BCubed F1: `-0.1717`
- Weighted ARI: `+0.0073` (`0.5350 -> 0.5424`)
- Weighted Pairwise F1: `-0.0143` (`0.5649 -> 0.5506`)
- Weighted BCubed F1: `-0.0212` (`0.6988 -> 0.6776`)

TTA deltas vs `lynx-crop-black` (Lynx validation only):
- `tta-hflip`: ARI `+0.0305`, Pairwise F1 `+0.0389`, BCubed F1 `+0.0270`
- `tta-vflip`: ARI `+0.0000`, Pairwise F1 `+0.0000`, BCubed F1 `+0.0000`
- `tta-hflip-vflip`: ARI `+0.0000`, Pairwise F1 `+0.0000`, BCubed F1 `+0.0000`

## Rigorous Artifact Checks

- Log health:
  - Searched `slurm-*.err` and `run-*.log` for `Traceback|ERROR|Exception`; none found.
- Submission integrity:
  - All submissions have `2410` lines (`2409` data rows + header).
  - `cluster_error_0` rows: `0` for `control-raw` and `lynx-crop-black`; `1463` for all three latest TTA runs.
  - TTA runs log: `Partial-dataset run detected; filling missing submission rows with cluster_error_0`.
- Shape checks:
  - All available `val/test_knn_{indices,scores}.npy` have shape `(n, 50)`.
- Isolation checks:
  - `control-raw` vs `lynx-crop-black`: non-target validation metrics are identical for `SalamanderID2025`, `SeaTurtleID2022`, `TexasHornedLizards`.
  - `control-raw` vs `lynx-crop-black`: non-target `clusters.csv` hashes are identical.
  - Non-target KNN arrays are not fully bitwise-identical across reruns for some datasets (`test_knn_scores.npy`, and `Salamander` `test_knn_indices.npy` differ), while summary metrics and final clusters remain unchanged.
- Lynx artifacts:
  - `clusters.csv` and KNN score hashes differ across all five settings, confirming the flip settings did alter embeddings/graphs.

## Reproducibility Notes

- Output directories were reused across multiple reruns on 2026-03-01.
- This report is based on the latest artifacts present in each run directory plus latest registry entries:
  - `control-raw`: `run-27274.log`
  - `lynx-crop-black`: `run-27275.log`
  - `lynx-crop-black-tta-hflip`: `run-27277.log`
  - `lynx-crop-black-tta-vflip`: `run-27278.log`
  - `lynx-crop-black-tta-hflip-vflip`: `run-27273.log`

## Artifacts

| Type | Location |
|------|----------|
| Logs | `experiments/02-preprocessing/002-lynx-crop-black-ablation/artifacts/slurm-*.{out,err}` |
| Run outputs | `experiments/02-preprocessing/002-lynx-crop-black-ablation/artifacts/{control-raw,lynx-crop-black,lynx-crop-black-tta-hflip,lynx-crop-black-tta-vflip,lynx-crop-black-tta-hflip-vflip}` |
| Registry | `experiments/02-preprocessing/002-lynx-crop-black-ablation/artifacts/experiment_registry.jsonl` |
| Visual sanity grids | `experiments/02-preprocessing/002-lynx-crop-black-ablation/visualizations/{lynx_before_crop_black_grid.png,lynx_after_crop_black_grid.png}` |

## Next Steps

- [x] Add and run `vflip` plus `hflip` and `hflip+vflip` variants.
- [x] Recompute and document Lynx deltas for all variants.
- [x] Recheck artifact integrity (logs, submissions, hashes, shapes).
- [ ] For fair weighted comparison of TTA, rerun TTA configs with `data.datasets` aligned to the full set used by `control-raw` and `lynx-crop-black`.
