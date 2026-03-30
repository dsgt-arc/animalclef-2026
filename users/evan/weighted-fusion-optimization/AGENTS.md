# Scope

This `AGENTS.md` applies to:

- `/users/evan/weighted-fusion-optimization`

This workspace is an AnimalCLEF 2026 clustering repository built around the staged package in `src/animalclef_pipeline/`. The active work is no longer the older flat `features_global.py` / `fusion.py` / `retrieval.py` layout. Current production code lives in the package submodules, while `examples/` and `experiments/_legacy/` are reference material.

# Local Research Memory

Keep planning, references, experiment notes, and working conclusions local to this repository.

- Maintain a simple workspace-root `STATUS.md` as the short handoff log for the current state of work.
- Update `STATUS.md` whenever a task materially changes active jobs, completed setup work, blockers, or next steps.
- Save docs, references, and research notes under `users/evan/weighted-fusion-optimization/docs/`.
- Use workspace-local `docs/references/` for useful external sources and papers.
- Use workspace-local `docs/concepts/working-knowledge.md` for the shared "what we currently know" record.
- Use workspace-local `docs/experiments/backlog.md` for queued experiment ideas that have not been materialized into `experiments/...` folders yet.
- Prefer the workspace-local `docs/` tree over the repo-root `docs/` tree when working in this scope, unless the user explicitly asks for repo-wide documentation.
- Update working knowledge only from completed, artifact-backed results. Do not promote claims from proposals, partial runs, or unchecked artifacts.
- Maintain the `Current Best-Known by Species` table in `docs/concepts/working-knowledge.md`.
- Use experiment-local `proposal.md` and `results.md` files as the source of truth for experiment planning and outcomes.
- Do not assume an external or separate spec system is in use for this workspace.

# Primary Objective

- The main competition objective is ARI improvement.
- Treat AnimalCLEF 2026 as an ARI-first clustering problem.
- In experiment design, result review, and follow-up recommendations, prioritize ARI before secondary metrics unless the user explicitly wants a different target.

# First-Read Context

When starting work here, read these first:

1. `plan.md`
2. `STATUS.md`
3. `src/animalclef_pipeline/__main__.py`
4. `src/animalclef_pipeline/run_experiment.py`
5. `experiments/01-baseline/README.md`
6. `experiments/02-preprocessing/README.md`
7. `experiments/000-template/{proposal.md,config.yaml,train.sbatch,results.md}`
8. `examples/animalclef-2026-baseline.py` to understand the competition hosts' baseline assumptions, model choices, and submission format
9. `experiments/salamander-segmentation/README.md` if the task touches salamander masking, SAM3, YOLO segmentation, or masked preprocessing
10. `docs/animalclef2026_species_overview.md` if the task depends on dataset composition or species-specific behavior
11. `docs/concepts/working-knowledge.md` to see the current best-known settings and stale/invalidated conclusions
12. `docs/experiments/backlog.md` to see queued experiment ideas, priorities, and what should be run next before creating new experiment folders
13. `docs/references/literature/animalclef-2025/README.md` if the task depends on prior competition methods, Salamander strategy, global/local fusion, calibration, or species-specialized ideas

There is no root `README.md`; the experiment-folder READMEs and `plan.md` carry most of the human-written context.

# Repository Layout

- `src/animalclef_pipeline/`
  - CLI and orchestration:
    - `__main__.py`: package CLI with `run`, `cross-val`, `pair-bench`, and `embed-only`
    - `main.py`: backward-compatible single-run entrypoint
    - `run_experiment.py`: multi-dataset orchestrator, summary writer, submission builder
    - `run_dataset.py`: per-dataset split -> fit -> predict wrapper
  - Dataset lifecycle:
    - `dataset_split.py`: species guard, CV / holdout split, calibration and validation subsets
    - `dataset_fit.py`: validation-side fit/tune path
    - `dataset_predict.py`: locked test-time inference path
  - Core modules:
    - `config.py`: dataclass config schema and validation; YAML `global` maps to `PipelineConfig.global_`
    - `data/`: metadata loading, dataset bundles, split helpers, datamodule utilities
    - `preprocess/`: crop, segmentation-backed transforms, multiview resolution, salamander spot preprocessing
    - `embed/`: global descriptor models and embedding pipelines
    - `shortlist/`: KNN graph build, mutual filtering, reranking
    - `match/`: wildlife-tools backends, Kornia backends, LoFTR, gating, feature normalization, salamander spot geometry
    - `calibrate/`: isotonic / platt calibration and orchestration
    - `fusion/`: weighted sum, WildFusion-style averaging, logistic, XGBoost fusion
    - `graph/`: graph build / prune helpers
    - `cluster/`: `agglo`, `components`, `hdbscan`, `leiden`, backend dispatch, selection
    - `eval/`: clustering metrics, calibration eval, graph diagnostics, reports, plots, pair benchmarking
    - `stages/`: stage-level helpers used by the fit/predict pipeline
    - `runners/`: cross-validation, pair benchmark, embedding-only, experiment registry logging
    - `submission/`: prediction-frame and submission utilities
    - Shared utilities: `logging.py`, `utils.py`
- `experiments/000-template/`
  - Canonical starting point for new experiments
  - Contract: `proposal.md`, `config.yaml`, `train.sbatch`, `results.md`
- `experiments/01-baseline/`
  - Active A0 baselines and CV -> public-LB anchor runs
  - Use this folder to understand expected baseline metrics and current default global-only behavior
- `experiments/02-preprocessing/`
  - Preprocessing ablations: TTA, `crop_black`, salamander SAM3 masking / crop variants, baseline comparisons
- `experiments/03-global-embeddings/`
  - Global descriptor and embedding-model experiments
- `experiments/04-retrieval-graph/`
  - KNN, reranking, graph construction, and retrieval-to-clustering handoff experiments
- `experiments/05-local-matching/`
  - Local matcher and pairwise-scoring experiments
- `experiments/06-calibration/`
  - Calibration method experiments
- `experiments/07-fusion/`
  - Fusion and channel-combination experiments
- `experiments/08-clustering/`
  - Clustering backend and threshold-selection experiments
- `experiments/09-lookup-discovery/`
  - Diagnostics, lookup, and discovery-oriented experiments
- `experiments/10-species-specialized/`
  - Species-specialized pipeline variants
- `experiments/11-ensembles/`
  - Ensemble and cross-run combination experiments
- `experiments/salamander-segmentation/`
  - Separate segmentation track for salamander masks, YOLO training, VLM/SAM3 feasibility, and prompt-fusion experiments
  - This track feeds the salamander preprocessing work but is not the main clustering pipeline itself
- `experiments/_legacy/`
  - Archived experiments from the earlier flat-pipeline era
  - Useful for historical comparisons and hypotheses, but not the current implementation path
- `scripts/segmentation/`
  - Standalone salamander segmentation utilities and documentation
- `examples/`
  - Reference scripts only
  - Includes `examples/animalclef-2026-baseline.py`, the competition hosts' baseline
  - Do not treat them as production code
- `docs/`
  - Research notes and dataset context
- `artifacts/`
  - Generated outputs, not source

# Competition Host Baseline

- `examples/animalclef-2026-baseline.py` is the competition hosts' provided baseline reference.
- Read it when you need to understand:
  - the official starter framing of the task
  - baseline model choices by species
  - the baseline clustering and submission format
  - which assumptions came from the competition materials versus this repo's later experiments
- Important baseline details from that file:
  - MegaDescriptor is used for `SalamanderID2025` and `SeaTurtleID2022`
  - MiewID is used for `LynxID2025` and `TexasHornedLizards`
  - the clustering baseline is DBSCAN on pairwise similarity with per-dataset `eps` values
  - it is a starter example, not the authoritative implementation for this repository
- Use it as a reference anchor when evaluating whether this repo has actually improved on the competition hosts' baseline logic.

# Active Entry Points

Prefer the package CLI for new work:

```bash
export UV_PROJECT_ENVIRONMENT=/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/.venv
export UV_CACHE_DIR="${SCRATCH:-$HOME/scratch}/animalclef-2026/.uv-cache"
export XDG_CACHE_HOME="$HOME/scratch/.cache"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export UV_LINK_MODE=clone

uv run python -m animalclef_pipeline run \
  --config experiments/000-template/config.yaml \
  --output-dir experiments/000-template/artifacts

uv run python -m animalclef_pipeline cross-val --config <config.yaml>
uv run python -m animalclef_pipeline pair-bench --config <config.yaml>
uv run python -m animalclef_pipeline embed-only --config <config.yaml>
```

Older `train.sbatch` files may still call `python -m animalclef_pipeline.main`; that path is intentionally kept backward compatible, but new or updated `sbatch` scripts should use `uv run` with the workspace `.venv` for reproducibility.

# Experiment Tracks

- `experiments/000-template/`: base contract for all new runs
- `experiments/01-baseline/`: baseline clustering runs; read this first if you need expected baseline metrics or a sanity-check config
- `experiments/02-preprocessing/`: active preprocessing ablations for global and salamander-specific view changes
- `experiments/03-global-embeddings/`: embedding backbone and descriptor sweeps
- `experiments/04-retrieval-graph/`: retrieval graph, rerank, and graph handoff sweeps
- `experiments/05-local-matching/`: local matching and pairwise-scoring experiments
- `experiments/06-calibration/`: calibration method sweeps
- `experiments/07-fusion/`: channel-combination and fusion experiments
- `experiments/08-clustering/`: clustering backend and threshold experiments
- `experiments/09-lookup-discovery/`: lookup and discovery-oriented analysis experiments
- `experiments/10-species-specialized/`: species-specialized pipelines
- `experiments/11-ensembles/`: ensemble runs
- `experiments/salamander-segmentation/`: segmentation-only experiments that support salamander preprocessing and spot-centric ideas
- `experiments/_legacy/`: old sweeps from the pre-refactor codebase; mine for ideas, not for direct imports or path assumptions

# Queued Experiment Backlog

Use one lightweight backlog file for unrun ideas instead of creating placeholder experiment directories.

- Keep queued ideas in `docs/experiments/backlog.md` until they are selected to run.
- Before creating a new `experiments/...` folder, add or update a backlog entry with:
  - priority and status
  - target species / scope
  - intended experiment track
  - readiness (`config-only` or `needs-code`)
  - base config or closest existing experiment
  - exact variables or matrix to sweep
  - why the run is worth doing now
  - what artifacts and metrics must be captured
  - what result would justify promotion into a real experiment folder or into working knowledge
- Keep backlog entries short. Prefer one summary table plus short per-item blocks.
- Do not create empty experiment directories for ideas that are still speculative or blocked.
- Once an idea is materialized, update the backlog entry with the actual experiment path and treat the experiment-local `proposal.md` / `results.md` as the source of truth.

# Experiment Workflow Contract

1. Start from `experiments/000-template/` or mirror the nearest active experiment in the correct track.
2. Set `experiment.name` and `logging.save_dir` in the local config.
3. Write or update `proposal.md` before running a new experiment.
4. Keep configs local to the experiment:
   - single run: `config.yaml`
   - sweep: `configs/*.yaml`
5. Send all outputs to that experiment's `artifacts/` subtree.
6. Record concrete metrics, failure modes, job IDs, output paths, and conclusions in `results.md`.
7. Keep experiment-folder READMEs aligned with the configs and artifacts that actually exist.

# Result Reporting Contract

Every experiment `results.md` should be decision-ready, not just descriptive.

- Required top-level status: `pending | valid | stale | invalidated`
- Required decision line: `Decision Impact`
- Required comparison section: host baseline, workspace baseline, and previous best-known for the relevant species/stage when available
- Required primary metric emphasis: ARI first
- Required reproducibility block: config path, output dir, job ID, datasets, split/fold, seed, and artifact/registry pointers
- Required artifact checks: log health, partial-dataset caveats, and any reason a result should not be trusted
- Required pipeline QA: call out any config mismatches, suspicious logs, stale outputs, or evaluation-protocol issues even if the run "worked"
- Required knowledge-update note: explicitly say whether `docs/concepts/working-knowledge.md` should change, and why
- When a result becomes outdated because code or preprocessing changed, mark the old result `stale` or `invalidated` instead of leaving it silently active
- When a result changes the best-known setting for a species or stage, update `docs/concepts/working-knowledge.md` in the same task

# Job Monitoring Contract

Use the repo-local status contract instead of relying on long-lived chat context.

- Standard run status lives under `<run_dir>/_status/`.
- Expected status files for V1 monitoring:
  - `started.json`
  - `heartbeat.json`
  - `progress.json`
  - `final.json`
  - `review_bundle.json`
  - `done.ok`
  - `done.fail`
- For automated review, read in this order:
  1. `_status/review_bundle.json`
  2. `_status/final.json`
  3. `summary.json`
  4. `experiment_registry.jsonl`
  5. logs only if the status bundle reports suspicious signals or missing artifacts
- Launchers that source `scripts/slurm/common_job_status.sh` should leave automatic Codex post-run review enabled unless the task explicitly calls for disabling it.
- Prefer `scripts/monitor/watch_slurm_job.py` for pulse checks and `scripts/monitor/codex_review_finished_job.py` for isolated Codex CLI post-run review.
- Prefer `codex exec --ephemeral` style automation for post-run review instead of resuming a large interactive session.
- After conclusions are written into `results.md` and `docs/concepts/working-knowledge.md`, compact or restart the chat context rather than carrying stale run history forward.

# Knowledge Promotion Contract

Use this rule to decide when a finding is strong enough to become shared workspace memory.

- Promote a finding into `docs/concepts/working-knowledge.md` only if it comes from a completed run with reviewed artifacts and a clear decision impact.
- Save useful external sources as local markdown notes under `docs/references/literature/` or `docs/references/deep-research/`; do not leave important paper takeaways only in chat.
- If a result only suggests a hypothesis, keep it in the experiment `results.md` and mark it as a follow-up question instead of promoting it as current knowledge.
- If a result supersedes an earlier conclusion, update the species table and mark the older conclusion `stale` or `invalidated` with a brief reason.
- Prefer phrasing claims as `current best-known` unless the evidence is unusually broad and stable.

# Output Contract

Typical run-level outputs:

- `summary.json`
- `submission.csv`
- `experiment_registry.jsonl` (usually written beside the experiment output directory)
- `_status/final.json`
- `_status/review_bundle.json`

Typical per-dataset outputs under `artifacts/<dataset>/`:

- `clusters.csv`
- `diagnostics.json`
- `calib_global_sim.npy`
- `calib_knn_indices.npy`
- `calib_knn_scores.npy`
- `val_knn_indices.npy`
- `val_knn_scores.npy`
- `test_knn_indices.npy`
- `test_knn_scores.npy`
- optional salamander spot caches under `spot_cache/`

Additional runner outputs:

- `cross-val`: `cv_summary.json`
- `pair-bench`: `pair_benchmark_summary.json` and per-dataset `pair_benchmark_metrics.json`

If `config.data.datasets` selects only a subset of benchmark datasets, `submission.csv` is intentionally backfilled with `cluster_error_0` for missing rows. That is acceptable for partial debugging runs and not acceptable for final submissions.

Do not hand-edit generated `.npy`, `.json`, `clusters.csv`, `submission.csv`, checkpoint files, or SLURM logs unless the task is explicitly about artifact repair.

# Environment And Cluster Constraints

- Home disk is limited. Use `~/scratch` for datasets, checkpoints, caches, and other large outputs; do not put them in `$HOME` or `/tmp`.
- This environment exposes `SCRATCH=/scratch/esmit61`; use `$SCRATCH` or `~/scratch` for scratch-backed storage, and use the workspace virtualenv at `/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/.venv`.
- The workspace `.venv` lives on `/projects` while `UV_CACHE_DIR` lives on `$SCRATCH`, so default `UV_LINK_MODE` to `clone` rather than `hardlink`.
- Set `XDG_CACHE_HOME="$HOME/scratch/.cache"` in `~/.bashrc` so general tool caches land on scratch.
- Before interactive `uv run` or `uv sync`, set:

```bash
export UV_PROJECT_ENVIRONMENT=/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/.venv
export UV_CACHE_DIR="${SCRATCH:-$HOME/scratch}/animalclef-2026/.uv-cache"
export XDG_CACHE_HOME="$HOME/scratch/.cache"
export UV_LINK_MODE=clone
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
```

- Prefer `UV_LINK_MODE=clone` here because `/projects` and `$SCRATCH` are different filesystems.
- `UV_LINK_MODE=copy` is acceptable but slower; use it only when link-based modes are unavailable.
- Never point environments, caches, or job-local state at `/tmp` in this workspace.
- In checked-in `sbatch` scripts, name the scratch bootstrap variables `AC_SCRATCH_ROOT`, `AC_RUNTIME_ROOT`, `AC_RUNTIME_DIR`, and `AC_CACHE_ROOT`.
- If a launcher needs compatibility temp exports for downstream tools, set `TMPDIR`, `TMP`, and `TEMP` to `AC_RUNTIME_DIR`, which must resolve under `$SCRATCH/animalclef-2026/runtime/<job-id>`.
- For SLURM jobs, use `uv run` inside the `sbatch` script so the configured project environment is respected, and keep caches/data/checkpoints and runtime scratch paths on scratch rather than temporary local disks.
- For new SLURM launcher scripts, use `#SBATCH --mem=32G` by default unless there is a specific measured reason to request less or more.
- The default dataset root in configs is `~/scratch/animalclef2026`.
- Keep model caches on scratch, not on home.
- For small expensive sweeps with a few independent variants, prefer splitting work across separate GPU jobs instead of serializing all variants in one long job. Example: a 4-way TTA sweep should usually be launched as 4 one-GPU tasks or a small array, not 1 job that runs all 4 variants back-to-back.
- Keep default SLURM fan-out modest. Do not submit large numbers of GPU jobs by default just because a sweep is parallelizable; unless the user explicitly wants broader parallelism, prefer roughly `2-4` concurrent GPU tasks and phase larger sweeps in batches.

# Best Practices For Future Agents

- Treat `src/animalclef_pipeline/` as the source of truth for behavior. Do not patch the production workflow by editing `examples/` or `_legacy/`.
- Treat `experiments/01-baseline/README.md` as the baseline behavior anchor before interpreting new regressions or gains.
- Treat `examples/animalclef-2026-baseline.py` as the competition-host baseline reference, not as the production pipeline or experiment runner.
- Keep `docs/concepts/working-knowledge.md` current, especially the species table and any entry that changes a default choice.
- If you add a new config field, algorithm, or pipeline branch, update both `src/animalclef_pipeline/config.py` and `experiments/000-template/config.yaml`.
- Keep dataset outputs species-separated. `dataset_split.py` enforces a single species per dataset bundle; do not bypass that unless the task explicitly redesigns the protocol.
- Use `local.skip_matching=true` for global-only runs instead of deleting channel definitions.
- For salamander masking or spot-based work, read both `experiments/salamander-segmentation/README.md` and `scripts/segmentation/README.md` before changing preprocessing code.
- `experiments/salamander-segmentation/` is the current repo-local segmentation track feeding the salamander preprocessing work.
- `_legacy/` experiments were built against the older flat module layout. Reuse the ideas, not the old filenames or import paths.
- Keep generated artifacts and large binary checkpoints out of ordinary code edits unless the user explicitly asks for them.
- The current CLI, staged package structure, and config schema are authoritative. Papers, Kaggle notebooks, and older examples are useful context but not a binding implementation spec.
- For prior AnimalCLEF method context, start with `docs/references/literature/animalclef-2025/README.md` and then read the specific 2025 participant notes that match the task.
- For automated run review, prefer the `_status/` contract and monitoring scripts over ad hoc log tailing.

# Practical Notes

- `config.py` maps YAML `global:` into `PipelineConfig.global_`; preserve that pattern rather than renaming the field throughout the codebase.
- `run_experiment.py` handles dataset iteration, summary writing, submission assembly, and experiment registry appends.
- `dataset_fit.py` is the validation-side tuning path; `dataset_predict.py` is the locked test-time inference path.
- `scripts/segmentation/segment_salamanders.py` is the standalone end-to-end salamander segmentation utility.
- There is no single docs index at the repo root. Use `plan.md`, track READMEs, and experiment-local `proposal.md` / `results.md` files for context.

# Reference Links

- Local 2025 writeup index: `/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/animalclef-2025/README.md`
- AnimalCLEF 2025 overview paper: https://ceur-ws.org/Vol-4038/paper_248.pdf
- AnimalCLEF 2025 first-place paper: https://ceur-ws.org/Vol-4038/paper_251.pdf
- AnimalCLEF 2025 Tim Riggins 7th-place paper: https://ceur-ws.org/Vol-4038/paper_249.pdf
- AnimalCLEF 2025 DS@GT LifeCLEF 103rd-place paper: https://ceur-ws.org/Vol-4038/paper_250.pdf
- AnimalCLEF 2025 already mygo 34th-place paper: https://ceur-ws.org/Vol-4038/paper_252.pdf
- AnimalCLEF 2025 second-place paper: https://ceur-ws.org/Vol-4038/paper_253.pdf
- AnimalCLEF 2025 dongyeonkim10 44th-place paper: https://ceur-ws.org/Vol-4038/paper_254.pdf
- AnimalCLEF 2026 Kaggle competition overview: https://www.kaggle.com/competitions/animal-clef-2026/overview
- wildlife-tools repository: https://github.com/WildlifeDatasets/wildlife-tools
- wildlife-tools examples: https://github.com/WildlifeDatasets/wildlife-tools/tree/main/examples
- Kornia documentation: https://kornia.readthedocs.io/en/stable/
- WildFusion paper: https://arxiv.org/abs/2408.12934
