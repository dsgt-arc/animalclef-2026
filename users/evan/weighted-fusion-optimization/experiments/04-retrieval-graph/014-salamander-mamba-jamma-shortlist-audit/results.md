# Results: 014-salamander-mamba-jamma-shortlist-audit

**Status**: `pending`
**Date Updated**: 2026-03-23
**Author**: Codex
**Decision Impact**: `014` is runnable on the fixed experiment-local path, and the launcher/runtime issues are no longer the main blocker. Full MambaGlue `28738_1` finished and underperformed the global control at `B=300`; full JamMa `28734_2` was canceled on 2026-03-23 at user request before it produced a decision-ready summary. Do not use the older `-cachefix1`, `-runtimefix1`, or `-runtimefix2` failures as evidence against the current launcher/script revision.

## Summary

This experiment is no longer blocked by the old control-path crash. The root cause was runtime contamination inside [train.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/train.sbatch): task `0` was inheriting the matcher-side NVIDIA HPC SDK CUDA 12.9 module even though the workspace Torch build is `2.10.0+cu128`. That mismatch reproduced the earlier MegaDescriptor `CUBLAS_STATUS_INVALID_VALUE` control failure and made the older `28721`/`-cachefix1` rerun invalid for judging MambaGlue or JamMa.

The checked-in launcher now isolates runtimes by task. Task `0` restores the plain workspace runtime for cache build and global control scoring, while matcher tasks can use their own branch-specific Python/runtime selection. This is documented in [ret07-matcher-runtime-isolation.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/runtime/ret07-matcher-runtime-isolation.md).

That fix is artifact-backed:

1. Control smoke `28728_0` under `RUN_DIR_SUFFIX=-runtimefixsmoke2` completed cleanly and wrote [summary.json](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/artifacts/salamander-mega-squarepad-vflip-global-runtimefixsmoke2/summary.json).
2. Full control `28729_0` under `RUN_DIR_SUFFIX=-runtimefix1` also completed cleanly, wrote [summary.json](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/artifacts/salamander-mega-squarepad-vflip-global-runtimefix1/summary.json), and left [_status/done.ok](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/artifacts/salamander-mega-squarepad-vflip-global-runtimefix1/_status/done.ok).

Once control started succeeding, the remaining failures were all matcher-local and were fixed in the experiment harness:

1. `28729_1` and `28729_2` failed with `ModuleNotFoundError: wildlife_datasets` because control-artifact reuse still tried to load competition metadata even when [preprocessed_cache_utils.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/scripts/preprocessed_cache_utils.py) had already provided the needed preprocessed frame. [run_matcher_shortlist_audit.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/scripts/run_matcher_shortlist_audit.py) now skips that unnecessary metadata dependency when `--control-run-dir` and `--preprocessed-cache-dir` are present.
2. `28732_1` exposed an environment split for MambaGlue: the dedicated Python 3.8 matcher env cannot install current `wildlife-tools`, which now requires Python `>=3.10`. The launcher now supports per-branch runtime modes, and MambaGlue runs on the workspace runtime while JamMa keeps the dedicated Python 3.8 env.
3. `28732_2` exposed a JamMa adapter bug in `_parse_match_output()` where tensor-valued fields were combined with Python `or`; that now uses explicit first-present lookup.
4. `28734_1` then exposed two MambaGlue adapter bugs: the in-memory dataset shim did not expose `metadata` / `col_label` like `wildlife-tools` expects, and the upstream `MambaGlue` constructor tried to load `checkpoint_best.tar` before our explicit `load_state_dict` path ran. Both are now fixed in the experiment-local script.

The current verification state is strong enough to say the experiment path is fixed:

1. MambaGlue smoke `28737_1` under `RUN_DIR_SUFFIX=-runtimefix5smoke` completed end-to-end and wrote [summary_table.csv](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/artifacts/salamander-mega-squarepad-vflip-mambaglue-runtimefix5smoke/summary_table.csv). On the 8-item smoke slice, `mambaglue` and `mambaglue_rrf` both preserved one-way and mutual pair recall `1.0` at effective `B=7`.
2. JamMa smoke `28739_2` under `RUN_DIR_SUFFIX=-runtimefix4smoke` also completed end-to-end and wrote [summary_table.csv](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/artifacts/salamander-mega-squarepad-vflip-jamma-runtimefix4smoke/summary_table.csv). On the same slice, `jamma` and `jamma_rrf` also preserved one-way and mutual pair recall `1.0` at effective `B=7`.
3. Full MambaGlue rerun `28738_1` under `RUN_DIR_SUFFIX=-runtimefix6` completed successfully on 2026-03-22, wrote [summary.json](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/artifacts/salamander-mega-squarepad-vflip-mambaglue-runtimefix6/summary.json), and established a real negative result: one-way `R@300` fell from `0.4521` in the reused global control to `0.1040` for raw `mambaglue`, while `mambaglue_rrf` still trailed control at `0.4150`.
4. Full JamMa rerun `28734_2` under `RUN_DIR_SUFFIX=-runtimefix3` was still in `Computing full NxN jamma score matrix.` when it was canceled on 2026-03-23 at user request, so no decision-ready JamMa `summary.json` exists yet.

This file remains `pending` because the JamMa branch does not have a completed full-dataset summary yet, not because the previous crash is still unresolved.

## Compare Against

- [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/008-global-backbone-shortlist-coverage-audit/results.md)
- [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit/results.md)
- [proposal.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/010-xfeat-shortlist-augmentation-audit/proposal.md)
- [mambaglue.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/retrieval/mambaglue.md)
- [jamma.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/retrieval/jamma.md)
- [pytorch-cuda-memory.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/runtime/pytorch-cuda-memory.md)
- [ret07-matcher-runtime-isolation.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/runtime/ret07-matcher-runtime-isolation.md)

## Reproducibility

- Config paths:
  - [salamander-mega-squarepad-vflip-global.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/configs/salamander-mega-squarepad-vflip-global.yaml)
  - [salamander-mega-squarepad-vflip-mambaglue.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/configs/salamander-mega-squarepad-vflip-mambaglue.yaml)
  - [salamander-mega-squarepad-vflip-jamma.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/configs/salamander-mega-squarepad-vflip-jamma.yaml)
- Superseded output dirs: removed after the 2026-03-22 cleanup because they were stale failed roots from older retry waves (`-retry2`, `-py38fix1`).
- Current on-disk rerun output dirs:
  - [salamander-mega-squarepad-vflip-global-runtimefixsmoke2](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/artifacts/salamander-mega-squarepad-vflip-global-runtimefixsmoke2)
  - [salamander-mega-squarepad-vflip-global-runtimefix1](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/artifacts/salamander-mega-squarepad-vflip-global-runtimefix1)
  - [salamander-mega-squarepad-vflip-mambaglue-runtimefix5smoke](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/artifacts/salamander-mega-squarepad-vflip-mambaglue-runtimefix5smoke)
  - [salamander-mega-squarepad-vflip-jamma-runtimefix4smoke](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/artifacts/salamander-mega-squarepad-vflip-jamma-runtimefix4smoke)
  - [salamander-mega-squarepad-vflip-mambaglue-runtimefix6](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/artifacts/salamander-mega-squarepad-vflip-mambaglue-runtimefix6)
  - [salamander-mega-squarepad-vflip-jamma-runtimefix3](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/artifacts/salamander-mega-squarepad-vflip-jamma-runtimefix3)
- Job IDs:
  - `28626_1`, `28626_2`, `28632_1`, `28637_1`, `28639_0`, `28639_1` failed
  - `28637_2` and `28639_2` were canceled
  - `28682_0`, `28682_1`, and `28682_2` all failed on 2026-03-22 under `RUN_DIR_SUFFIX=-py38fix1`
  - `28682_0` failed first because it timed out waiting for the shared preprocessing cache lock
  - `28682_1` and `28682_2` then failed because [train.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/train.sbatch) blocks matcher tasks on a successful task-`0` control run
  - `28721_0`, `28721_1`, and `28721_2` all failed on 2026-03-22 under `RUN_DIR_SUFFIX=-cachefix1`
  - `28721_0` reused the ready preprocessing cache, then failed on `node41` with the same MegaDescriptor-side `CUBLAS_STATUS_INVALID_VALUE` path seen in the older control failures
  - `28721_1` and `28721_2` did not surface matcher-runtime errors; both exited only after [train.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/train.sbatch) detected `Control run failed: ...global-cachefix1`
  - `28728_0` completed on 2026-03-22 under `RUN_DIR_SUFFIX=-runtimefixsmoke2`; it built the 8-item subset cache, wrote `summary.json`, and exited `0:0`
  - `28729_0` completed on 2026-03-22 under `RUN_DIR_SUFFIX=-runtimefix1`; it reused the full preprocessing cache, wrote `summary.json`, and left `_status/done.ok`
  - `28729_1` and `28729_2` failed on superseded matcher-script issues after the control run started succeeding
  - `28732_1` failed on the superseded MambaGlue environment split (`wildlife_tools` unavailable in the Python 3.8 matcher env)
  - `28732_2` failed on the superseded JamMa tensor-truthiness parser bug
  - `28734_1` failed on the superseded MambaGlue adapter/weight-loading bugs; `28734_2` was canceled on 2026-03-23 at user request while still in the long full NxN JamMa scoring stage, so this branch has no completed full-run summary yet
  - `28737_1` completed on 2026-03-22 under `RUN_DIR_SUFFIX=-runtimefix5smoke`; this is the current successful MambaGlue smoke verification run
  - `28738_1` completed on 2026-03-22 under `RUN_DIR_SUFFIX=-runtimefix6`; it wrote `summary.json` and showed that MambaGlue underperformed the matched global control at `B=300`
  - `28739_2` completed on 2026-03-22 under `RUN_DIR_SUFFIX=-runtimefix4smoke`; this is the current successful JamMa smoke verification run
- External setup knobs:
  - `MAMBAGLUE_REPO_DIR`, `MAMBAGLUE_WEIGHTS_PATH`, `MAMBAGLUE_PYTHON`
  - `JAMMA_REPO_DIR`, `JAMMA_CKPT_PATH`, `JAMMA_MAIN_CFG_PATH`, `JAMMA_DATA_CFG_PATH`, `JAMMA_PYTHON`

## Artifact Validity Checks

- Log health: the retained failure forensics are [slurm-28721_0.err](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/artifacts/slurm-28721_0.err), [slurm-28729_1.err](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/artifacts/slurm-28729_1.err), [slurm-28729_2.err](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/artifacts/slurm-28729_2.err), [slurm-28732_1.err](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/artifacts/slurm-28732_1.err), [slurm-28732_2.err](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/artifacts/slurm-28732_2.err), and [slurm-28734_1.err](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/artifacts/slurm-28734_1.err). The new verification artifacts are the successful smoke summaries [summary.json](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/artifacts/salamander-mega-squarepad-vflip-mambaglue-runtimefix5smoke/summary.json) and [summary.json](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/artifacts/salamander-mega-squarepad-vflip-jamma-runtimefix4smoke/summary.json). The current production rerun logs are `slurm-28738_1.*` for full MambaGlue and `slurm-28734_2.*` for full JamMa.
- Partial-dataset caveat: intentional retrieval-only audit; no clustering or submission is expected.
- Submission / summary integrity: the control rerun, both matcher smokes, and the full MambaGlue rerun produced valid `summary.json` / `summary_table.csv` artifacts. There is still no decision-ready full JamMa summary because `28734_2` was canceled before completion.
- Reused outputs or stale artifacts: the early stale run dirs that contained only incomplete `_status/` files were already removed, and the 2026-03-22 cleanup also removed the superseded `*-retry2` and `*-py38fix1` failed roots plus the older SLURM logs. The `*-cachefix1`, `*-runtimefix1`, and `*-runtimefix2` matcher failures are now superseded by the current script revision; keep them only as failure forensics until the live full runs finish.
- Status contract integrity: correct for the latest failed rerun roots. The older canceled / partial roots were stale and have been cleaned up.
- Trust level: pending. The old `-cachefix1` evidence is invalid for the current launcher path, while the smoke run is valid only as a launcher/runtime verification artifact.

## Pipeline QA

- Config / output consistency: the configs are coherent, the cache-ready logic is working, the control/runtime split is working, MambaGlue now uses the workspace runtime, and JamMa now uses the dedicated Python 3.8 matcher env. The remaining task is deciding whether JamMa merits a better-instrumented relaunch.
- Evaluation protocol issues: none beyond the retrieval-only caveat.
- Implementation concerns: the cache-build race is fixed for the checked-in launcher, but the `14400` second timeout in [preprocessed_cache_utils.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/scripts/preprocessed_cache_utils.py) is still below the observed cold-build time and will matter again if the shared cache must be rebuilt from scratch.
- Error summary:
  - older runs: preprocessing-triggered `CUBLAS_STATUS_INVALID_VALUE`
  - latest `28682` rerun: preprocessing-cache lock timeout in task `0`, then control-gated launcher exits in tasks `1` and `2`
  - latest `28721` rerun: cache reuse worked, but the global control still hit MegaDescriptor-side `CUBLAS_STATUS_INVALID_VALUE`, then both matcher legs exited via control gating
  - post-control fixes: `28729_1`/`28729_2` metadata import mismatch, `28732_1` MambaGlue env split, `28732_2` JamMa tensor truthiness, and `28734_1` MambaGlue adapter/weight loading; all are fixed in the current script/launcher revision
  - current verification state: control reruns plus both matcher smokes succeeded, full MambaGlue `28738_1` completed with a negative retrieval result, and full JamMa `28734_2` was canceled before summary generation

## Knowledge Update

- Working-knowledge change required: no
- Why: the fixed launcher is now verified, but the full matcher comparison has not finished yet.

## Next Steps

1. Treat full MambaGlue `28738_1` as the current completed retrieval result for this experiment and use its [summary.json](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/artifacts/salamander-mega-squarepad-vflip-mambaglue-runtimefix6/summary.json) as the source of truth.
2. Decide whether JamMa should be relaunched at all; if yes, fix observability and cold-cache timeout risk first so a new long run is easier to trust and monitor.
3. If JamMa is not relaunched, close this experiment as a partial result: launcher fixed, MambaGlue negative, JamMa incomplete due to user cancellation.
4. Keep all of these changes outside `src/animalclef_pipeline/` unless a future relaunch reveals a separate production-code bug that the experiment-local launcher can no longer isolate.
