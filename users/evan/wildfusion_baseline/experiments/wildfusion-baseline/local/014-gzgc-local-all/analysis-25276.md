[94m[1m| [0m[90m Glob     [0m{"path":".","pattern":"users/evan/wildfusion_baseline/experiments/wildfusion-baseline/local/014-gzgc-local-all/**/results*.json"}
[94m[1m| [0m[90m Glob     [0m{"path":".","pattern":"users/evan/wildfusion_baseline/experiments/wildfusion-baseline/local/014-gzgc-local-all/**/*.json"}
[96m[1m| [0m[90m Read     [0musers/evan/wildfusion_baseline/experiments/wildfusion-baseline/local/014-gzgc-local-all/proposal.md
[96m[1m| [0m[90m Read     [0musers/evan/wildfusion_baseline/experiments/wildfusion-baseline/local/014-gzgc-local-all/results.md
[96m[1m| [0m[90m Read     [0musers/evan/wildfusion_baseline/experiments/wildfusion-baseline/local/014-gzgc-local-all/artifacts/p-megaL384_c-megadescriptor-l-384_sp-lg_disk-lightglue_aliked-lightglue_cal-isotonic_k-1_B-300_tr0.8_val0.5_seed0_bbox_timing.json
[96m[1m| [0m[90m Read     [0musers/evan/wildfusion_baseline/experiments/wildfusion-baseline/local/014-gzgc-local-all/artifacts/p-megaL384_c-megadescriptor-l-384_sp-lg_disk-lightglue_aliked-lightglue_cal-isotonic_k-1_B-300_tr0.8_val0.5_seed0_bbox.json
# Analysis: Local Baseline (GZGC, Local Matcher Column: all, no LoFTR)

## Summary
Hypothesis can’t be confirmed yet because baseline metrics aren’t present in the provided files. The run completed and produced accuracy/ECE for the all‑LightGlue column, but deltas vs `local/009-gzgc-local-none` are missing, so support for the hypothesis is currently inconclusive.

## Metrics
| Metric | Value | Notes |
|--------|-------|-------|
| Top‑1 accuracy | 0.9699248120300752 | From `.../artifacts/..._bbox.json`; baseline/delta not available |
| ECE | 0.0595325814536341 | From `.../artifacts/..._bbox.json`; baseline/delta not available |
| Total wall time | 42045.05 s | From `..._bbox_timing.json`; ~11.7 hours |
| ms per query | 5717.48 ms | From timing metadata; likely includes calibration/inference overhead |

## Observations
- Results files exist even though `results.md` still says “Pending run”, so documentation is out of sync.
- Calibration is the dominant cost (fit_calibration ~40,517 s), which dwarfs inference (~1,521 s).
- Local column includes `superpoint-lightglue`, `disk-lightglue`, `aliked-lightglue` with isotonic calibration, k=1, B=300, bbox enabled.

## Confounders
- Single seed only (split_seed=0).
- LoFTR excluded by design; comparison is LightGlue‑only locals.
- Batch size halved due to OOM (noted in proposal), which can affect throughput and possibly calibration dynamics.
- Baseline metrics missing, so no verified delta vs `local/009-gzgc-local-none`.

## Next Steps
- Populate `users/evan/wildfusion_baseline/experiments/wildfusion-baseline/local/014-gzgc-local-all/results.md` with the metrics above.
- Load baseline metrics from `local/009-gzgc-local-none` and compute deltas for Top‑1 and ECE.
- If deltas are <1 pp, consider a second seed to check variance.
- Optional: run the DINOv2 priority row to match the proposal’s Table 4 comparison.
