# Experiments Workflow (users/evan/experiments)

This directory holds experiment proposals, results, sbatch scripts, and artifacts for Evan's runs.

## Structure

- Each experiment lives in `NNN-name/` with `proposal.md`, `results.md`, and `train.sbatch`.
- Artifacts (logs, JSON outputs, timing JSON) are stored in `NNN-name/artifacts/`.
- Automatic analysis outputs are stored as `analysis-<jobid>.md` in the experiment directory.

## How runs work

1. `train.sbatch` sets `EXPERIMENT_DIR` and `ARTIFACTS_DIR` to the experiment directory.
2. The CLI writes result + timing JSONs to the artifacts directory.
3. After the run, the analysis hook runs `users/evan/experiments/_analyze_experiment.sh`.

## Analysis automation (OpenCode or Claude)

The analysis script is CLI-agnostic:

- If `opencode` is available, it runs `opencode run --command analyze-experiment` using
  `.opencode/commands/analyze-experiment.md` as the prompt.
- Else if `claude` is available, it runs `claude -p` with the same analysis prompt.
- The latest non-timing JSON in `artifacts/` is used as the primary results input.
- Any CLI output (including warnings) is captured into the analysis file so it does not pollute SLURM logs.

The output is saved to:

```
users/evan/experiments/<experiment>/analysis-<SLURM_JOB_ID>.md
```

## Running an experiment

From the experiment directory:

```
sbatch train.sbatch
```

To run analysis manually:

```
users/evan/experiments/_analyze_experiment.sh \
  users/evan/experiments/001-megadescriptor-shark-baseline \
  users/evan/experiments/001-megadescriptor-shark-baseline/artifacts
```

## Adding a new experiment

1. Copy `000-template/` to a new `NNN-name/` directory.
2. Update `EXPERIMENT_DIR` in `train.sbatch`.
3. Keep the analysis hook in place to generate `analysis-<jobid>.md` after runs.
