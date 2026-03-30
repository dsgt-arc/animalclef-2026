# Salamander A0 B050 Threshold Modernization

This pack materializes the current-code Salamander threshold-modernization questions at `retrieval.b=50`.

It is built to answer the questions in the right order:

1. does the historical single-threshold `[0.3]` route still hold up at `B=50`?
2. does a multi-threshold ladder beat the single-threshold control?
3. at `B=50`, is the better local route `matches` or `match_ratio`, and does `platt` or `isotonic` help more?
4. if the route improves, does a higher local evidence budget help under the same shortlist budget?
5. once that route is promoted into the wildlife core-4 stack, does weighted or learned fusion exploit it better than equal averaging?

## Current Scope

This pack directly covers the threshold-modernization questions that are runnable in the current repository:

- single vs multi-threshold wildlife-tools local channels
- multi-threshold plus `sum_confidence` / `mean_confidence` soft summaries
- `matches` vs `match_ratio`
- `none`, `platt`, and `isotonic`
- local evidence budget through `local_resize_long_edge` and `local_max_kp`
- `equal_average`, `linear`, `logistic`, and optional `xgboost`

It does not pretend to answer the code-blocked follow-ups:

- beta calibration
- wildlife-tools LightGlue `depth_confidence` and `width_confidence` controls

Those should become later code tasks only if this pack shows real B50 signal.

## Files

- `configs/base-sal28-b050.yaml`
- `scripts/materialize_threshold_modernization.py`
- `submit_threshold_modernization.sbatch`
- `proposal.md`
- `results.md`

## Phases

- `route_surface`
  - grouped-CV single-channel `wt_aliked_lg`
  - compares single `[0.3]` against a multi-threshold ladder
  - adds a `multi_soft` family that keeps the ladder and appends `sum_confidence` and `mean_confidence`
  - compares `matches` and `match_ratio`
  - compares `none`, `platt`, and `isotonic`
- `budget_surface`
  - grouped-CV local budget sweep for the winning route
  - default budget variants: `384/1024`, `448/1536`, `448/2048`
- `core4_fusion`
  - grouped-CV wildlife core-4 follow-up under the winning route
  - includes a single-threshold control plus multi-threshold equal-average and weighted-linear variants
- `learned_fusion`
  - grouped-CV learned-fusion challengers against the best weighted linear control
  - default learned methods: `logistic`, `xgboost`

## Defaults

- dataset: `SalamanderID2025`
- global branch: raw A0 `MegaDescriptor-L-384`
- shortlist: `k=50`, `b=50`, `mutual_knn=true`
- discovery route channel: `wt_aliked_lg`
- default multi-threshold ladder: `0.15,0.25,0.35,0.50,0.70`
- later-phase anchor route defaults:
  - `score_mode=matches`
  - `calibration=platt`
  - `threshold_family=multi`
  - `local_resize_long_edge=384`
  - `local_max_kp=1024`

Override the anchor route after reviewing the earlier phase if the winner differs from the default carry-forward assumptions.

## Examples

Preview the route matrix without submitting:

```bash
PHASE=route_surface \
DRY_RUN=1 \
bash experiments/07-fusion/007-salamander-a0-b050-threshold-modernization/submit_threshold_modernization.sbatch
```

Submit the default route matrix:

```bash
PHASE=route_surface \
sbatch experiments/07-fusion/007-salamander-a0-b050-threshold-modernization/submit_threshold_modernization.sbatch
```

If the route winner is `match_ratio + platt + multi_soft`, carry it into the budget phase:

```bash
PHASE=budget_surface \
ANCHOR_SCORE_MODE=match_ratio \
ANCHOR_CALIBRATION=platt \
ANCHOR_THRESHOLD_FAMILY=multi_soft \
sbatch experiments/07-fusion/007-salamander-a0-b050-threshold-modernization/submit_threshold_modernization.sbatch
```

If the winning route at `B=50` also prefers `448 / 1536`, carry that into the core-4 phase:

```bash
PHASE=core4_fusion \
ANCHOR_SCORE_MODE=matches \
ANCHOR_CALIBRATION=platt \
ANCHOR_THRESHOLD_FAMILY=multi \
ANCHOR_LOCAL_RESIZE_LONG_EDGE=448 \
ANCHOR_LOCAL_MAX_KP=1536 \
sbatch experiments/07-fusion/007-salamander-a0-b050-threshold-modernization/submit_threshold_modernization.sbatch
```

Run only the logistic learned-fusion follow-up:

```bash
PHASE=learned_fusion \
LEARNED_METHODS_CSV=logistic \
sbatch experiments/07-fusion/007-salamander-a0-b050-threshold-modernization/submit_threshold_modernization.sbatch
```
