# Salamander Baseline Row Merge

This workflow builds full Kaggle submissions that keep the non-Salamander rows fixed to the reviewed `001-baseline-megadescriptor` submission while swapping only the `SalamanderID2025` rows.

Use this when you want public-LB movement to mean "the Salamander change helped or hurt" rather than "something anywhere in the benchmark changed."

## Inputs

- Full baseline submission:
  - `experiments/11-ensembles/001-salamander-baseline-row-merge/configs/001-baseline-megadescriptor-submission.yaml`
  - output path: `experiments/11-ensembles/001-salamander-baseline-row-merge/artifacts/001-baseline-megadescriptor-submission/submission.csv`
- Salamander-only submission candidates:
  - `experiments/10-species-specialized/003-salamander-anchor-challengers/configs/salamander-anchor-le448-kp1536-submission.yaml`
  - `experiments/10-species-specialized/003-salamander-anchor-challengers/configs/salamander-anchor-le448-kp1536-rawavg-submission.yaml`

## Launch All Three

Run the full baseline submission plus the two Salamander-only candidates on three separate GPUs with:

```bash
sbatch experiments/10-species-specialized/003-salamander-anchor-challengers/run_submission_triplet.sbatch
```

Array task mapping:

- `0`: full `001-baseline-megadescriptor` submission
- `1`: Salamander anchor submission
- `2`: Salamander raw-avg submission

## Run Order

1. Generate or reuse the full baseline submission.
2. Run the Salamander-only candidate with `python -m animalclef_pipeline run`.
3. Merge only the `cluster_SalamanderID2025_*` rows from the Salamander-only submission into the frozen full baseline submission.
4. Submit the merged full file to Kaggle.

## Candidate Runs

```bash
export UV_PROJECT_ENVIRONMENT=/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/.venv
export UV_CACHE_DIR="${SCRATCH:-$HOME/scratch}/animalclef-2026/.uv-cache"
export XDG_CACHE_HOME="$HOME/scratch/.cache"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export UV_LINK_MODE=clone

uv run python -m animalclef_pipeline run \
  --config experiments/11-ensembles/001-salamander-baseline-row-merge/configs/001-baseline-megadescriptor-submission.yaml

uv run python -m animalclef_pipeline run \
  --config experiments/10-species-specialized/003-salamander-anchor-challengers/configs/salamander-anchor-le448-kp1536-submission.yaml

uv run python -m animalclef_pipeline run \
  --config experiments/10-species-specialized/003-salamander-anchor-challengers/configs/salamander-anchor-le448-kp1536-rawavg-submission.yaml
```

## Merge Commands

Anchor:

```bash
uv run python experiments/11-ensembles/001-salamander-baseline-row-merge/scripts/merge_species_submission_rows.py \
  --base-submission experiments/11-ensembles/001-salamander-baseline-row-merge/artifacts/001-baseline-megadescriptor-submission/submission.csv \
  --species-submission experiments/10-species-specialized/003-salamander-anchor-challengers/artifacts/submission/salamander-anchor-le448-kp1536/submission.csv \
  --output experiments/11-ensembles/001-salamander-baseline-row-merge/artifacts/baseline-plus-salamander-anchor/submission.csv
```

Raw-avg:

```bash
uv run python experiments/11-ensembles/001-salamander-baseline-row-merge/scripts/merge_species_submission_rows.py \
  --base-submission experiments/11-ensembles/001-salamander-baseline-row-merge/artifacts/001-baseline-megadescriptor-submission/submission.csv \
  --species-submission experiments/10-species-specialized/003-salamander-anchor-challengers/artifacts/submission/salamander-anchor-le448-kp1536-rawavg/submission.csv \
  --output experiments/11-ensembles/001-salamander-baseline-row-merge/artifacts/baseline-plus-salamander-anchor-rawavg/submission.csv
```

## Expected Behavior

- The baseline submission must already be a full 2409-row file with no `cluster_error_0` placeholders.
- The Salamander-only candidate submission will still be 2409 rows, but every non-Salamander row will be `cluster_error_0`.
- The merge script replaces only the `SalamanderID2025` predictions and leaves every other row unchanged.

## Why This Exists

- `cross-val` is for local model selection, not Kaggle submission generation.
- `run` writes the actual `submission.csv`.
- A Salamander-only `run` is intentionally a partial submission and is not meaningful to upload directly.
- Merging into a frozen full baseline submission makes Kaggle diffs interpretable.
