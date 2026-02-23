[0m
[0m> build · gpt-5.3-codex

[0m→ [0mRead users/evan/wildfusion_baseline/experiments/wildfusion-baseline/local/005-ws-local-lg-sp
[0m→ [0mRead users/evan/wildfusion_baseline/experiments/wildfusion-baseline/local/005-ws-local-lg-sp/artifacts
[0m→ [0mRead users/evan/wildfusion_baseline/experiments/wildfusion-baseline/local/005-ws-local-lg-sp/proposal.md
[0m→ [0mRead users/evan/wildfusion_baseline/experiments/wildfusion-baseline/local/005-ws-local-lg-sp/results.md
[0m→ [0mRead users/evan/wildfusion_baseline/experiments/wildfusion-baseline/local/005-ws-local-lg-sp/artifacts/p-megaL384_c-megadescriptor-l-384_sp-lg_cal-isotonic_k-1_B-300_tr0.8_val0.5_seed0_bbox_timing.json
[0m→ [0mRead users/evan/wildfusion_baseline/experiments/wildfusion-baseline/local/005-ws-local-lg-sp/artifacts/p-megaL384_c-megadescriptor-l-384_sp-lg_cal-isotonic_k-1_B-300_tr0.8_val0.5_seed0_bbox.json
[0m✱ [0mGlob "*.json"[90m in users/evan/wildfusion_baseline/experiments/wildfusion-baseline/local/005-ws-local-lg-sp/artifacts · 2 matches[0m
# Analysis: 005-ws-local-lg-sp

## Summary

The experiment outcome is positive and the hypothesis appears strongly supported: adding the LG-SP local matcher to the global `megadescriptor-l-384` setup improves Top-1 substantially over the global-only baseline (`local/003-ws-local-none`). The observed gain (+13.74 pp) is far above the +1.0 pp success criterion, and calibration also improves slightly (lower ECE).

## Metrics
| Metric | Value | Notes |
|--------|-------|-------|
| Top-1 accuracy | 0.7771 | From `..._bbox.json`; baseline 0.6397, delta +0.1374 (+13.74 pp) |
| ECE | 0.0565 | Baseline 0.0621, delta -0.0056 (better calibration) |
| Success criterion check | Pass | Required >= +1.0 pp Top-1; observed +13.74 pp |
| Total wall time | 11,693.49 s (~3.25 h) | From latest JSON (`..._bbox_timing.json`) |
| Calibration fit time | 10,661.53 s | ~91.2% of total runtime; dominant cost |
| Inference time | 1,026.15 s | ~8.8% of runtime; much smaller than calibration |

## Observations
- The quantitative improvement is large and directionally clean: both accuracy and ECE improve.
- Runtime profile is highly skewed toward `fit_calibration`; this is the main bottleneck, not inference.
- Configuration in artifacts is consistent with proposal intent: `k=1`, `B=300`, isotonic calibration, bbox enabled, seed 0, LG-SP included.
- Latest JSON by modification time is the timing artifact, and it confirms execution completed end-to-end.

## Confounders
- Single-seed result (`split_seed=0`): no variance/confidence interval, so robustness is unknown.
- Shortlisting budget `B=300` may interact with local matcher gains and limit generalization to other budgets.
- Execution metadata shows `num_workers=32`, while proposal setup states 8 CPU cores; this mismatch can affect reproducibility/runtime comparisons.
- `results.md` still has `Job ID | TBD`, reducing experiment traceability.

## Next Steps
- Run at least 2-4 additional seeds and report mean/std for Top-1 and ECE.
- Repeat with at least one alternate shortlist budget (e.g., `B=100`, `B=500`) to test sensitivity of the LG-SP gain.
- Compare this run directly against other local columns from the sweep under identical settings to confirm relative ranking.
- If runtime matters, optimize or cache calibration workflow first, since it dominates total wall time.
- Update metadata hygiene in `results.md` (final job ID, consistent artifact paths, worker/core note).
