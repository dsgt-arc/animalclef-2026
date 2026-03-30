# Salamander A0 Kornia Tuning Ladder

This pack is the staged ARI-first follow-up to:

- [002-salamander-a0-kornia-calibration-ladder](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/002-salamander-a0-kornia-calibration-ladder)
- [2026-03-18-kornia-runtime-and-tuning-review.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/deep-research/2026-03-18-kornia-runtime-and-tuning-review.md)

It is intentionally narrow:

- only `kornia_disk_lg` and `kornia_disk_smnn`
- only `platt`
- only the raw-count Salamander A0 `k300_b300` route
- fold-0 discovery first, grouped 5-fold confirmation second

## Phases

### `disk_lg_budget`

Sweep:

- `local.kornia_max_kp`: `1024,1536,2048`
- `local.local_resize_long_edge`: `320,352,384`
- channel: `kornia_disk_lg`

### `disk_lg_pair_volume`

Sweep the shortlist and gating on top of a selected `disk_lg` anchor.

Defaults:

- anchor `kornia_max_kp=2048`
- anchor `local_resize_long_edge=384`
- `retrieval.b`: `200,250,300`
- gating: `off,on`

Override the anchor after phase 1 if the winning `disk_lg` setting differs:

```bash
PHASE=disk_lg_pair_volume \
ANCHOR_KORNIA_MAX_KP=1536 \
ANCHOR_LOCAL_RESIZE_LONG_EDGE=352 \
DRY_RUN=1 \
bash experiments/06-calibration/005-salamander-a0-kornia-tuning-ladder/submit_kornia_tuning_ladder.sbatch
```

### `disk_smnn_budget`

Sweep:

- `local.kornia_max_kp`: `1024,1536,2048`
- `local.local_resize_long_edge`: `320,352,384`
- channel: `kornia_disk_smnn`

Run this only if `kornia_disk_smnn + platt` still looks like the best Kornia branch after the `disk_lg` tuning work.

## Launch Examples

Preview a phase without submitting:

```bash
DRY_RUN=1 \
PHASE=disk_lg_budget \
bash experiments/06-calibration/005-salamander-a0-kornia-tuning-ladder/submit_kornia_tuning_ladder.sbatch
```

Submit a single fold-0 config:

```bash
PHASE=disk_lg_budget \
CONFIG_NAMES_CSV=005-sal24-disk-lg-budget-kp1536-r352-cal-platt \
sbatch experiments/06-calibration/005-salamander-a0-kornia-tuning-ladder/submit_kornia_tuning_ladder.sbatch
```

Promote a selected config into grouped CV:

```bash
PHASE=disk_lg_budget \
RUNNER_KIND=cross_val \
CONFIG_NAMES_CSV=005-sal24-disk-lg-budget-kp1536-r352-cal-platt \
sbatch experiments/06-calibration/005-salamander-a0-kornia-tuning-ladder/submit_kornia_tuning_ladder.sbatch
```

## Decision Logic

- Rank fold-0 variants by `ari_selected`.
- Prefer the faster config when ARI is within `0.01` of the best.
- Only grouped 5-fold winners should update shared working knowledge.
