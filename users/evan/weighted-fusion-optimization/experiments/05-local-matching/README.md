# Local Matching Experiments

This folder tracks experiments on pairwise local evidence added after the global shortlist.

## Scope

- wildlife-tools and Kornia channel sweeps
- LOFTR enablement and local image sizing
- gating thresholds and shortlist budgets
- `match_score_mode` and count-threshold variants
- pair benchmark driven matcher selection

## Typical Questions

- Which local channels actually improve ARI after calibration and fusion?
- Should channels be species-specific?
- Does local matching fix fragmentation or just add noise?

## New Experiment

Copy `../000-template` into a new `NNN-name/` folder and include pair benchmark outputs when local channels are changed.

## Active Experiments

- `001-salamander-aliked-operating-point`: Phase A sweep of `local_resize_long_edge` x `local_max_kp` on top of the current reviewed Salamander winner from `008` `tta-vflip`, with selected-variant CV confirmation wired in.
- `003-salamander-a0-local-budget-bootstrap`: Salamander-only raw-A0 local bootstrap that established `k=300` / `b=300` as the stronger shortlist branch over `k=50` / `b=50` for the later raw-A0 local ladder.
- `004-salamander-a0-wildfusion-ladder`: shared raw-A0 Salamander infrastructure pack for the modularized WildFusion-style ladder.
- `005-salamander-a0-pairbench-screen`: dedicated raw-A0 Salamander `pairbench` screen, kept in the local-matching track instead of mixing it with calibration and fusion folders.
- `002-lynx-miew-cropblack-local-bakeoff`: Lynx-only 8-variant discovery sweep over `none` vs `crop_black` and single-channel wildlife-tools local matching (`wt_disk_lg`, `wt_aliked_lg`, `wt_superpoint_lg`) on top of the reviewed raw Miew anchor.
- `002-cross-species-pair-benchmark-bakeoff`: materialized `MAT-01` single-channel `pair-bench` bakeoff for Lynx, Salamander, and SeaTurtle, with exact-runtime preservation and pair/global-consistency checks before ranking channels.
