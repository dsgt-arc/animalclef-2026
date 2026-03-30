# Job Monitoring

This workspace uses a small `_status/` contract so run monitoring does not depend on long-lived chat context.

## Status Files

Each run directory should contain:

- `_status/started.json`
- `_status/heartbeat.json`
- `_status/progress.json`
- `_status/final.json`
- `_status/review_bundle.json`
- `_status/done.ok`
- `_status/done.fail`

If Codex review is explicitly enabled and runs successfully, expect:

- `_status/codex-review.json`
- `_status/codex-review.md`
- `_status/codex-review.stdout.log`
- `_status/codex-review.stderr.log`

`review_bundle.json` is the first file both humans and Codex should read for post-run review.
`codex-review.md` is the human-readable review artifact. The stdout/stderr logs are transport/debug traces, not the primary review output.

## Read Order

For pulse checks:

1. `_status/heartbeat.json`
2. `_status/progress.json`
3. SLURM state (`squeue`, then `sacct`)

For completed-run review:

1. `_status/review_bundle.json`
2. `_status/final.json`
3. `summary.json`
4. `experiment_registry.jsonl`
5. logs only if the bundle reports suspicious signals

## Scripts

- `scripts/slurm/common_job_status.sh`: shared launcher helper for heartbeat, completion sentinels, and optional best-effort post-run Codex review
- `scripts/monitor/watch_slurm_job.py`: pulse checker that can optionally trigger Codex review
- `scripts/monitor/codex_review_finished_job.py`: isolated Codex CLI post-run review entrypoint

## Automatic Post-Run Review

- Jobs that source `scripts/slurm/common_job_status.sh` now keep automatic Codex review disabled by default.
- Set `AC_CODEX_AUTO_REVIEW=1` to opt a specific job back into automatic review on exit.
- When enabled, the helper writes `_status/done.ok` or `_status/done.fail` first, then attempts Codex review and writes both `_status/codex-review.json` and `_status/codex-review.md`.
- The helper passes `schemas/codex/review_result.schema.json` when that schema exists.
- Codex review is best-effort: experiment success or failure is still determined by the pipeline and launcher exit code, not by whether Codex review itself succeeds.
- Optional overrides:
  - `AC_CODEX_BIN` to choose a different Codex binary
  - `AC_CODEX_MODEL` to set a model override
  - `AC_CODEX_OUTPUT_SCHEMA` to point at a different output schema
  - `AC_CODEX_OUTPUT_PATH` to write the review somewhere other than `_status/codex-review.json`
  - `AC_CODEX_MARKDOWN_PATH` to write the markdown companion somewhere other than `_status/codex-review.md`

## Codex CLI Guidance

- Prefer `codex exec --ephemeral` for automated post-run reviews.
- Save Codex review output into the run's `_status/` directory.
- Read `_status/codex-review.md` for the quick human summary only when a run opted into Codex review, and fall back to `_status/codex-review.json` when you need machine-readable fields.
- Treat `results.md`, `working-knowledge.md`, and `_status/review_bundle.json` as durable memory.
- Once durable files are updated, compact or restart the interactive context instead of carrying old run history forward.

For a manual rerun of the review step:

```bash
python3 scripts/monitor/codex_review_finished_job.py \
  --run-dir <run_dir> \
  --workspace-root /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization \
  --output-schema schemas/codex/review_result.schema.json
```
