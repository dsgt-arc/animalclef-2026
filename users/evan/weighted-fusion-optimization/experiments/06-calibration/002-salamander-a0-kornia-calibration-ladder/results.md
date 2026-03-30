# Results: 002-salamander-a0-kornia-calibration-ladder

**Status**: `pending`
**Date Completed**: TBD
**Author**: Codex
**Decision Impact**: the Kornia LightGlue bug is fixed; `kornia_disk_smnn + platt` remains the strongest finished Kornia single-channel discovery run, and `kornia_disk_lg + platt` is now a valid second-place challenger

## Summary

This folder is the modularized home for the Kornia calibration stage that used to live only inside the shared `SAL-17` umbrella pack.

Default route:

- `local.match_score_mode=matches`
- `fusion.uncalibrated_local_normalization=none`
- default calibration sweep is `platt,isotonic`
- `none` should be treated as an explicit override, not the default path

Reviewed state as of `2026-03-18`:

- the original `kornia_disk_lg` jobs failed before dataset execution:
  - `28378` `kornia_disk_lg + platt`
  - `28379` `kornia_disk_lg + isotonic`
- failure cause for both original jobs:
  - `TypeError: LightGlueMatcher.__init__() got an unexpected keyword argument 'features'`
- fix applied:
  - `src/animalclef_pipeline/match/lightglue.py` now instantiates Kornia `LightGlueMatcher` with the current `feature_name` contract and a backward-compatible fallback path
- fixed reruns completed successfully:
  - `28393` `kornia_disk_lg + platt`
  - `28394` `kornia_disk_lg + isotonic`

## Reviewed Finished Runs

| Channel | Calibration | Job | ARI | Pairwise F1 | BCubed F1 | Threshold | Pred Clusters | Decision note |
|------|-------------|-----|-----|-------------|-----------|-----------|---------------|---------------|
| `kornia_disk_smnn` | `platt` | `28376` | `0.4173` | `0.4341` | `0.6823` | `0.70` | `39` | strongest finished Kornia run |
| `kornia_disk_lg` | `platt` | `28393` | `0.3734` | `0.3860` | `0.6384` | `0.70` | `44` | rerun succeeded; strong second-place Kornia result |
| `kornia_keynet_smnn` | `platt` | `28372` | `0.3524` | `0.3636` | `0.6527` | `0.70` | `46` | solid third-place result |
| `kornia_disk_lg` | `isotonic` | `28394` | `0.3267` | `0.3393` | `0.6213` | `0.80` | `46` | rerun succeeded; behind platt but viable |
| `kornia_disk_smnn` | `isotonic` | `28377` | `0.3171` | `0.3333` | `0.6112` | `0.80` | `41` | competitive, but clearly behind platt |
| `kornia_keynet_smnn` | `isotonic` | `28373` | `0.2850` | `0.2963` | `0.6053` | `0.85` | `48` | below the strongest Kornia finalists |
| `kornia_disk_adalam` | `isotonic` | `28375` | `0.1884` | `0.2018` | `0.5717` | `0.75` | `50` | weak |
| `kornia_keynet_adalam` | `isotonic` | `28371` | `0.1765` | `0.1930` | `0.5683` | `0.75` | `49` | weak |
| `kornia_disk_adalam` | `platt` | `28374` | `0.0429` | `0.1179` | `0.5493` | `0.55` | `24` | effectively non-competitive |
| `kornia_keynet_adalam` | `platt` | `28370` | `0.0000` | `0.0909` | `0.1185` | `0.05` | `1` | degenerate collapse to one cluster |

## Comparison

- Best finished Kornia run:
  - `kornia_disk_smnn + platt`
  - fold-0 `ARI 0.4173`
- Strongest single-channel wildlife control on grouped CV:
  - [004-salamander-a0-score-mode-calibration-route-decision](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/004-salamander-a0-score-mode-calibration-route-decision)
  - `wt_disk_lg + matches + platt`
  - mean 5-fold `ARI 0.3831`
- Strongest single-fold wildlife route-discovery control:
  - `wt_aliked_lg + matches + platt`
  - fold-0 `ARI 0.4624`

Interpretation:

- Kornia is still live. The top finished Kornia set is now:
  - `kornia_disk_smnn + platt`
  - `kornia_disk_lg + platt`
  - `kornia_keynet_smnn + platt`
- `platt` is the better Kornia calibrator on the channels that matter.
- Kornia still does not beat the best single-fold wildlife `ALIKED + raw + platt` result.
- No Kornia result should change shared default knowledge yet because this remains fold-0 discovery only.

## Artifact Health

- The original eight non-`disk_lg` runs wrote `summary.json`, `_status/final.json`, and `_status/done.ok`.
- The original `kornia_disk_lg` runs wrote `_status/final.json` and `_status/done.fail`, with no `summary.json`.
- The fixed reruns `28393` and `28394` both wrote `summary.json`, `_status/final.json`, and `_status/done.ok`.
- The original failures should be treated as historical implementation failures, not as negative algorithmic evidence.

## Reproducibility

- Experiment path: [002-salamander-a0-kornia-calibration-ladder](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/002-salamander-a0-kornia-calibration-ladder)
- Output root: [artifacts/runs/k300_b300/ari_kornia](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/002-salamander-a0-kornia-calibration-ladder/artifacts/runs/k300_b300/ari_kornia)
- Dataset: `SalamanderID2025`
- Split: grouped outer fold `0/5` with nested inner fold `0/3`
- Jobs:
  - completed: `28370` to `28377`
  - failed: `28378`, `28379`
  - fixed reruns: `28393`, `28394`

## Next Steps

1. If you want a Kornia-only promotion candidate right now, the two realistic grouped-CV candidates are:
   - `kornia_disk_smnn + platt`
   - `kornia_disk_lg + platt`
2. Treat `isotonic` as secondary on the Kornia side unless a later fold-0 or grouped-CV check says otherwise.
3. Do not update [working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md) from this file yet.
