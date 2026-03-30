# Salamander A0 Local Budget Bootstrap

This experiment is the first local-matching bootstrap off raw A0 for `SalamanderID2025`.

It answers one narrow question before any broader local sweep:

1. does adding one `ALIKED + LightGlue` wildlife-tools channel help raw A0 at the original shortlist budget `k=50`, `b=50`?
2. if local matching helps, is a much denser shortlist budget `k=300`, `b=300` better enough to justify carrying that branch forward?

In repo terms, `aliked_lightglue` is the wildlife-tools channel `wt_aliked_lg`.

## Files

- `configs/01-a0-wt-aliked-lg-k050-b050.yaml`
  - raw A0 Salamander-only anchor plus one `wt_aliked_lg` local channel
  - retrieval `k=50`, `b=50`
- `configs/02-a0-wt-aliked-lg-k300-b300.yaml`
  - same stack, but retrieval `k=300`, `b=300`
- `train-k050-b050.sbatch`
  - run the first step
- `train-k300-b300.sbatch`
  - run the second step
- `proposal.md`
  - why this bootstrap exists
- `results.md`
  - placeholder for review notes after the runs finish

## Recommended Order

Run these one at a time:

1. `sbatch experiments/05-local-matching/003-salamander-a0-local-budget-bootstrap/train-k050-b050.sbatch`
2. review against [001-baseline-megadescriptor/results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/001-baseline-megadescriptor/results.md)
3. `sbatch experiments/05-local-matching/003-salamander-a0-local-budget-bootstrap/train-k300-b300.sbatch`
4. choose which shortlist budget branch becomes the base for the next Salamander local experiments

## What Stays Fixed

- dataset: `SalamanderID2025` only
- preprocessing: raw A0 (`default_mode: none`)
- global model: `megadescriptor-l-384`
- TTA: off
- local channel: one `wt_aliked_lg`
- local score mode: `match_ratio`
- fusion: `equal_average` with `rank` normalization
- clustering: `components`

The only deliberate branch variable here is retrieval shortlist density.
