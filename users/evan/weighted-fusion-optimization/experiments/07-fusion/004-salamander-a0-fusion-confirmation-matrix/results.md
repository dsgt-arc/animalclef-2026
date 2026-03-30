# Results: 004-salamander-a0-fusion-confirmation-matrix

**Status**: `pending`
**Last Updated**: 2026-03-18
**Author**: Codex
**Decision Impact**: partial optimizer/backend evidence only; the broad matrix was intentionally stopped and replaced by a narrower all-5-fold robustness check in `005`

## Planned Phases

| Phase | Purpose | Default variants |
|------|---------|------------------|
| `optimizer_backend` | confirm whether the new backend-aware linear path changes the winning backend or optimizer | `agglo|components` x `powell|random_dirichlet|differential_evolution` |
| `wildlife_subset` | confirm the right wildlife-only channel subset under the selected backend/optimizer | `core2`, `core3_sift`, `core3_superpoint`, `core4`, `core5_loftr` |
| `kornia_addon` | test narrow Kornia add-ons separately before broad mixing | wildlife anchor, `+kornia_disk_smnn`, `+kornia_disk_lg` |
| `mixed_finalist` | compare curated mixed stacks and optional learned-fusion challengers | wildlife anchor, each single Kornia add-on, top-2 Kornia mix |
| `all_channel_stress` | audit curated stack vs full wildlife+Kornia stack at the end | wildlife anchor, all channels |

## Comparison Anchor

- Current best-known reviewed Salamander config:
  - `experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision`
  - grouped 5-fold mean `ari_selected=0.4586`
  - raw wildlife core-4 `matches + platt + powell_linear`

## Reproducibility

- Experiment path: `experiments/07-fusion/004-salamander-a0-fusion-confirmation-matrix`
- Main launcher: `submit_confirmation_matrix.sbatch`
- Base config: `configs/base-sal21-core4.yaml`
- Runner script: `experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/run_cross_val_config.sbatch`
- Canceled worker jobs:
  - `28427`: `agglo + linear/powell`
  - `28428`: `agglo + linear/random_dirichlet`
  - `28429`: `agglo + linear/differential_evolution`
  - `28430`: `components + linear/powell`
  - `28431`: `components + linear/random_dirichlet`
  - `28432`: `components + linear/differential_evolution`

## Current State

- `optimizer_backend` was launched and produced partial fold evidence.
- The broad matrix was intentionally stopped before completion to replace it with a narrower all-5-fold robustness check:
  - [005-salamander-a0-random-dirichlet-robustness](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/005-salamander-a0-random-dirichlet-robustness)
- Treat all `004` fold summaries as exploratory signal only until a later task reruns any remaining phase intentionally.

## Review Checklist

- Record grouped 5-fold mean/std `ari_selected`
- Record Pairwise F1 and BCubed F1
- Record the selected backend and tuned threshold behavior
- Record cluster profile: `n_clusters`, singleton rate, largest-cluster share
- Record runtime and any failed or missing fold artifacts
- Note whether `docs/concepts/working-knowledge.md` should change

## Notes

- Run phases in order unless a later phase is being launched intentionally as a manual challenger.
- The all-channel stress test is an audit step, not the primary discovery route.
- The intended later `mixed_finalist` comparison remains `linear` vs `logistic` vs `xgboost`, but it is blocked on selecting the linear anchor cleanly.
