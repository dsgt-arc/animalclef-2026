# Proposal: 003-salamander-a0-wildlife-paper-faithful-ladder

**Status**: ready-to-run
**Created**: 2026-03-17
**Author**: Codex

## Objective

- Primary metric: `ari_selected`
- Target scope: `SalamanderID2025` only
- Decision target: test whether a more public-paper-faithful raw count branch can beat the repo's current ratio-based Phase B branch

## Summary

Historical Salamander evidence in this repo does **not** currently favor raw counts. `006-salamander-aliked-body-score-ablation` found `raw-ratio=0.1923` versus `raw-count=0.1870`, and the later square-pad line also promoted ratio scoring rather than count scoring.

But that is still not the same question as the public WildFusion-style papers. The public 2025 winner notes and webmaking's WildFusion stage emphasize local match counts, calibration, and weighted fusion. This pack isolates that hypothesis cleanly:

- keep the same raw A0 `k300_b300` shortlist branch
- keep one wildlife-tools channel per run
- switch from `match_ratio` to raw `matches`
- disable uncalibrated rank normalization
- compare `none`, `platt`, and `isotonic`

If this branch wins, the right conclusion will not be "ratio was wrong." The right conclusion will be "raw counts only become competitive once used in the calibrated paper-style way."
