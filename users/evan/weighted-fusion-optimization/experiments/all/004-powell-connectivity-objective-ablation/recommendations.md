# Recommendations: Stronger Connectivity-Objective Ablation

Date: 2026-02-22

## Why the prior A/B looked null

- Validation graph was very dense in the completed run (`n_val=106`, `k=100`), so connectivity constraints were close to unconstrained behavior.
- Powell regularization defaults can keep weights near uniform, which can hide objective differences.

## Config changes applied for a stronger test

These are now updated in both configs:

- `data.dataset_caps.SalamanderID2025.val_max_per_id: 8` (was `4`)
- `data.dataset_caps.SalamanderID2025.val_max_total: 400` (was `220`)
- `retrieval.k: 30` (was `100`)
- `retrieval.b: 30` (was `20`)
- `fusion.weight_floor: 0.0` (explicit)
- `fusion.entropy_reg: 0.0` (explicit)
- `fusion.num_restarts: 8` (was default `2`)

Only this key still differs between A/B arms:

- `fusion.use_connectivity_in_objective: false` vs `true`

This keeps the ablation isolated while making connectivity meaningfully restrictive.

## How to confirm the stronger ablation

1. Run the array job:
   - `sbatch experiments/all/004-powell-connectivity-objective-ablation/train.sbatch`
2. Compare validation graph sparsity and connected components from each run's `val_knn_indices.npy`.
3. Compare learned `weights`, `alpha`, and `val.ari_agglo_tuned` in each `diagnostics.json`.
4. Compare final outputs:
   - `sha256sum .../clusters.csv`
   - `sha256sum .../submission.csv`

If hashes still match, the objective switch likely has low practical effect under this feature stack, not a code-wiring bug.

## Optional follow-up (if still null)

- Run the same A/B over multiple seeds (`42, 43, 44, 45, 46`) and compare mean/std of `val.ari_selected`.
- Add a small retrieval sweep (`k in {20, 30, 40}`) and inspect when connectivity starts to change final clusters.
