# Salamander Anchor Challenger Pack

This experiment materializes the current Salamander shortlist from the 2026-03-17 review inside the species-specialized track.

These configs are intentionally `SalamanderID2025` only. They are for:

- grouped-CV confirmation on the current best stack
- Salamander slice reruns that can later be merged into a full submission
- public-LB scouting only if you already have a full non-Salamander submission to splice them into

They are not drop-in final full-benchmark submission configs. The current package config schema does not support mixing different per-species global/local stacks cleanly in one YAML, so applying the Salamander stack to all datasets would be misleading.

Important:

- The `*-submission.yaml` files use `single_holdout`, not grouped CV.
- Their local `ari_selected` values are submission-probe diagnostics on the nested eval subset and are not directly comparable to grouped-CV numbers like `SAL-08` `le448-kp1536` `0.3141`.

## Files

- `configs/salamander-anchor-le448-kp1536.yaml`
  - Current best trustworthy production-stack Salamander config.
  - Matches reviewed `SAL-08` winner: `sam3_masked_rgb_square_pad` + MegaDescriptor + `tta_vflip` + single `wt_aliked_lg` channel + `448 / 1536`.
- `configs/salamander-anchor-le448-kp1536-rawavg.yaml`
  - Same as anchor, but adds the raw full-frame global view with `multiview_pool=average`.
  - This is the only multiview challenger still carried in this pack.
- `configs/salamander-anchor-le448-kp1536-submission.yaml`
  - Submission-time version of the anchor.
  - Uses `single_holdout` and writes to `artifacts/submission/`.
- `configs/salamander-anchor-le448-kp1536-rawavg-submission.yaml`
  - Submission-time version of the raw-avg challenger.
  - Uses `single_holdout` and writes to `artifacts/submission/`.
- `run_submission_triplet.sbatch`
  - Folder-local 3-task launcher for the full baseline submission plus the two Salamander submission candidates.
  - Use this when you want all three Kaggle ingredients generated together on separate GPUs.

## What To Compare

Recommended priority:

1. `salamander-anchor-le448-kp1536.yaml`
2. `salamander-anchor-le448-kp1536-rawavg.yaml`

Use the anchor as the control for every Salamander follow-up.

## What To Combine

Current recommendation:

- Start with the anchor alone.
- Only build a 2-way Salamander ensemble if `rawavg` survives grouped CV or clearly helps public LB.
- Prefer `anchor + rawavg`.
- Do not combine body-TTA, orientation-canonicalized, spot-geometry, rerank, non-mutual, or reduced-`b` variants into this candidate set on current evidence.

## Confirmation Runs

Run this before spending many Kaggle submissions:

1. Two-way grouped CV: anchor vs `rawavg`

Suggested commands:

```bash
export UV_PROJECT_ENVIRONMENT=/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/.venv
export UV_CACHE_DIR="${SCRATCH:-$HOME/scratch}/animalclef-2026/.uv-cache"
export XDG_CACHE_HOME="$HOME/scratch/.cache"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export UV_LINK_MODE=clone

uv run python -m animalclef_pipeline cross-val \
  --config experiments/10-species-specialized/003-salamander-anchor-challengers/configs/salamander-anchor-le448-kp1536.yaml

uv run python -m animalclef_pipeline cross-val \
  --config experiments/10-species-specialized/003-salamander-anchor-challengers/configs/salamander-anchor-le448-kp1536-rawavg.yaml
```

## Kaggle Candidate Runs

Use `run`, not `cross-val`, for Kaggle candidate files:

```bash
uv run python -m animalclef_pipeline run \
  --config experiments/10-species-specialized/003-salamander-anchor-challengers/configs/salamander-anchor-le448-kp1536-submission.yaml

uv run python -m animalclef_pipeline run \
  --config experiments/10-species-specialized/003-salamander-anchor-challengers/configs/salamander-anchor-le448-kp1536-rawavg-submission.yaml
```

As of 2026-03-17, both submission probes have already been run locally:

- `anchor` scored `ari_selected=0.1820`
- `rawavg` scored `ari_selected=0.1383`

Those numbers are useful only as `single_holdout` diagnostics and should not be compared directly to grouped-CV Salamander benchmarks.

To launch the full baseline submission plus both Salamander candidate submissions as a 3-task, 3-GPU array:

```bash
sbatch experiments/10-species-specialized/003-salamander-anchor-challengers/run_submission_triplet.sbatch
```

## Kaggle Scouting Order

If you want to probe Kaggle before full confirmation, use this order:

1. Anchor
2. Anchor + raw-avg multiview

Important:

- Running these YAMLs directly will produce Salamander-only submissions with backfilled rows for other species.
- For a meaningful Kaggle test, splice the Salamander rows from these runs into a full multi-species submission assembled elsewhere.
- The merge workflow is materialized in `experiments/11-ensembles/001-salamander-baseline-row-merge/`.

## Why These Two

- The anchor is the best reviewed Salamander config on the staged package.
- `rawavg` is the only challenger that showed a large fold-0 upside without being an obvious negative branch.
