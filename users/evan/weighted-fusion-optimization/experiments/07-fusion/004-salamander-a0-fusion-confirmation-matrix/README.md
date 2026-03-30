# Salamander A0 Fusion Confirmation Matrix

This pack materializes the rigorous follow-up matrix after the backend-agnostic linear fusion implementation.

It is built to answer the Salamander ARI-first questions in the right order:

1. does `agglo + powell` still win once linear fusion is backend-agnostic?
2. is the reviewed wildlife core-4 still the right wildlife subset under the new optimizer path?
3. do the strongest Kornia channels help as narrow add-ons?
4. if a mixed stack helps, does learned fusion help further?
5. does a final all-channel stress test beat the curated stack?

## Files

- `configs/base-sal21-core4.yaml`
- `scripts/materialize_confirmation_matrix.py`
- `submit_confirmation_matrix.sbatch`
- `proposal.md`
- `results.md`

## Phases

- `optimizer_backend`
  - grouped-CV comparison of `agglo` and `components` across `powell`, `random_dirichlet`, and `differential_evolution`
- `wildlife_subset`
  - wildlife-only subset confirmation using the selected backend/linear optimizer
- `kornia_addon`
  - narrow Kornia add-on matrix against the wildlife anchor
- `mixed_finalist`
  - curated mixed-stack confirmation with `linear` and optional learned-fusion challengers
- `all_channel_stress`
  - final curated-vs-all audit under the selected backend/optimizer

## Defaults

- base branch: raw A0 `k300_b300`
- score route: `local.match_score_mode=matches`
- calibration: `platt`
- current anchor backend: `agglo`
- current anchor linear optimizer: `powell`
- current anchor channel set: wildlife core-4 `wt_aliked_lg`, `wt_disk_lg`, `wt_sift_lg`, `wt_superpoint_lg`

Override the anchor backend or optimizer in later phases only after the earlier grouped-CV comparison proves a better route.

## Examples

Preview the backend/optimizer matrix without submitting:

```bash
PHASE=optimizer_backend \
DRY_RUN=1 \
bash experiments/07-fusion/004-salamander-a0-fusion-confirmation-matrix/submit_confirmation_matrix.sbatch
```

Submit the default backend/optimizer matrix:

```bash
PHASE=optimizer_backend \
sbatch experiments/07-fusion/004-salamander-a0-fusion-confirmation-matrix/submit_confirmation_matrix.sbatch
```

If `components + differential_evolution` wins, rerun the wildlife subset phase under that anchor:

```bash
PHASE=wildlife_subset \
ANCHOR_BACKEND=components \
ANCHOR_LINEAR_OPTIMIZER=differential_evolution \
sbatch experiments/07-fusion/004-salamander-a0-fusion-confirmation-matrix/submit_confirmation_matrix.sbatch
```

Run only the narrow Kornia add-on configs:

```bash
PHASE=kornia_addon \
CONFIG_NAMES_CSV=004-sal23-kornia_addon-wildlife-anchor-cal-platt-backend-agglo-linear-powell,004-sal23-kornia_addon-plus-kornia-disk-smnn-cal-platt-backend-agglo-linear-powell,004-sal23-kornia_addon-plus-kornia-disk-lg-cal-platt-backend-agglo-linear-powell \
sbatch experiments/07-fusion/004-salamander-a0-fusion-confirmation-matrix/submit_confirmation_matrix.sbatch
```

Keep the final all-channel run as an audit, not the first discovery step.
