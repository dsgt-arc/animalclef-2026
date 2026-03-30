# Salamander A0 Wildlife Multichannel Route Decision

This pack is the dedicated follow-up for the question:

- when `ALIKED`, `DISK`, `SIFT`, and `SUPERPOINT` are fused together, does `match_ratio + platt` still win?
- or does `matches + platt` stay better once the full sparse wildlife stack is combined?
- after the route is fixed, does `powell_linear` beat `equal_average` on the same multichannel stack?

The default stack in this pack is:

- `wt_aliked_lg`
- `wt_disk_lg`
- `wt_sift_lg`
- `wt_superpoint_lg`

`wt_loftr` is intentionally not in the default route comparison because `match_ratio` already falls back to raw counts for LoFTR in the current repo, which muddies the route interpretation. If you still want the all-five stack later, override `CHANNEL_NAMES_CSV`.

## Main Entry Point

- [submit_multichannel_route_decision.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision/submit_multichannel_route_decision.sbatch)

## Default Matrix

Each submission launches grouped 5-fold CV for one score route and both fusion methods:

- `equal_average`
- `powell_linear`

with:

- `calibration.method=platt`
- `clustering.method=agglo` via the shared finalist-fusion materializer

Run the full default core-4 matrix with two commands:

```bash
SCORE_ROUTE=ratio \
sbatch experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision/submit_multichannel_route_decision.sbatch
```

```bash
SCORE_ROUTE=raw \
sbatch experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision/submit_multichannel_route_decision.sbatch
```

That produces four grouped-CV configs total:

- `ratio + equal_average`
- `ratio + powell_linear`
- `raw + equal_average`
- `raw + powell_linear`

## Optional All-Five Override

If you want to add `LoFTR` after the core-4 result is clear:

```bash
SCORE_ROUTE=raw \
CHANNEL_NAMES_CSV=wt_aliked_lg,wt_disk_lg,wt_sift_lg,wt_superpoint_lg,wt_loftr \
sbatch experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision/submit_multichannel_route_decision.sbatch
```

## Notes

- Default runner is grouped 5-fold CV.
- Default calibration is `platt` only.
- Default outputs for grouped CV land under `artifacts/cross_val/` in this folder.
