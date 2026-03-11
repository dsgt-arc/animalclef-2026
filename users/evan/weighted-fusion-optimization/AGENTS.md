<!-- OPENSPEC:START -->
# OpenSpec Instructions

These instructions are for AI assistants working in this project.

Always open `@/openspec/AGENTS.md` when the request:
- Mentions planning or proposals (words like proposal, spec, change, plan)
- Introduces new capabilities, breaking changes, architecture shifts, or big performance/security work
- Sounds ambiguous and you need the authoritative spec before coding

Use `@/openspec/AGENTS.md` to learn:
- How to create and apply change proposals
- Spec format and conventions
- Project structure and guidelines

Keep this managed block so 'openspec update' can refresh the instructions.

<!-- OPENSPEC:END -->

# Scope

This `AGENTS.md` applies to:

- `/users/evan/weighted-fusion-optimization`

This workspace is an AnimalCLEF 2026 clustering repository built around the staged package in `src/animalclef_pipeline/`. The active work is no longer the older flat `features_global.py` / `fusion.py` / `retrieval.py` layout. Current production code lives in the package submodules, while `examples/` and `experiments/_legacy/` are reference material.

# OpenSpec Note

Keep the managed block above. At the time of writing, this workspace does not have a checked-in `openspec/` directory. If a task implies planning/spec work and no OpenSpec files exist locally, use `plan.md` plus experiment-local `proposal.md` files as the planning source of truth instead of inventing a new spec system.

# First-Read Context

When starting work here, read these first:

1. `plan.md`
2. `src/animalclef_pipeline/__main__.py`
3. `src/animalclef_pipeline/run_experiment.py`
4. `experiments/01-baseline/README.md`
5. `experiments/02-preprocessing/README.md`
6. `experiments/000-template/{proposal.md,config.yaml,train.sbatch,results.md}`
7. `experiments/salamander-seg/README.md` if the task touches salamander masking, SAM3, YOLO segmentation, or masked preprocessing
8. `docs/animalclef2026_species_overview.md` if the task depends on dataset composition or species-specific behavior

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
- `experiments/salamander-seg/`
  - Separate segmentation track for salamander masks, YOLO training, VLM/SAM3 feasibility, and prompt-fusion experiments
  - This track feeds the salamander preprocessing work but is not the main clustering pipeline itself
- `experiments/_legacy/`
  - Archived experiments from the earlier flat-pipeline era
  - Useful for historical comparisons and hypotheses, but not the current implementation path
- `scripts/segmentation/`
  - Standalone salamander segmentation utilities and documentation
- `examples/`
  - Reference scripts only
  - Do not treat them as production code
- `docs/`
  - Research notes and dataset context
- `artifacts/`
  - Generated outputs, not source

# Active Entry Points

Prefer the package CLI for new work:

```bash
export UV_PROJECT_ENVIRONMENT=~/scratch/animalclef-2026/.venv
export UV_LINK_MODE=copy

uv run python -m animalclef_pipeline run \
  --config experiments/000-template/config.yaml \
  --output-dir experiments/000-template/artifacts

uv run python -m animalclef_pipeline cross-val --config <config.yaml>
uv run python -m animalclef_pipeline pair-bench --config <config.yaml>
uv run python -m animalclef_pipeline embed-only --config <config.yaml>
```

Older `train.sbatch` files may still call `python -m animalclef_pipeline.main`; that path is intentionally kept backward compatible.

# Experiment Tracks

- `experiments/000-template/`: base contract for all new runs
- `experiments/01-baseline/`: baseline clustering runs; read this first if you need expected metrics or a sanity-check config
- `experiments/02-preprocessing/`: active preprocessing ablations for global and salamander-specific view changes
- `experiments/salamander-seg/`: segmentation-only experiments that support salamander preprocessing and spot-centric ideas
- `experiments/_legacy/`: old sweeps from the pre-refactor codebase; mine for ideas, not for direct imports or path assumptions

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

# Output Contract

Typical run-level outputs:

- `summary.json`
- `submission.csv`
- `experiment_registry.jsonl` (usually written beside the experiment output directory)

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

- Home disk is limited. Do not create venvs, caches, or large temporary outputs in `$HOME`.
- Before interactive `uv run` or `uv sync`, set:

```bash
export UV_PROJECT_ENVIRONMENT=~/scratch/animalclef-2026/.venv
export UV_LINK_MODE=copy
export HF_HOME=~/scratch/.cache/huggingface
export TORCH_HOME=~/scratch/.cache/torch
```

- For SLURM jobs, prefer `UV_PROJECT_ENVIRONMENT="${TMPDIR}/${SLURM_JOB_ID}/.venv"` when `TMPDIR` is available.
- Prefer short `TMPDIR` paths under `/tmp` or another short scratch path to avoid long Unix socket paths in multiprocessing-heavy jobs.
- The default dataset root in configs is `~/scratch/animalclef2026`.
- Keep model caches on scratch, not on home.

# Best Practices For Future Agents

- Treat `src/animalclef_pipeline/` as the source of truth for behavior. Do not patch the production workflow by editing `examples/` or `_legacy/`.
- Treat `experiments/01-baseline/README.md` as the baseline behavior anchor before interpreting new regressions or gains.
- If you add a new config field, algorithm, or pipeline branch, update both `src/animalclef_pipeline/config.py` and `experiments/000-template/config.yaml`.
- Keep dataset outputs species-separated. `dataset_split.py` enforces a single species per dataset bundle; do not bypass that unless the task explicitly redesigns the protocol.
- Use `local.skip_matching=true` for global-only runs instead of deleting channel definitions.
- For salamander masking or spot-based work, read both `experiments/salamander-seg/README.md` and `scripts/segmentation/README.md` before changing preprocessing code.
- `experiments/salamander-seg/01-masks` is the current SAM3 cleanup/profile reference for salamander masked preprocessing.
- `_legacy/` experiments were built against the older flat module layout. Reuse the ideas, not the old filenames or import paths.
- Keep generated artifacts and large binary checkpoints out of ordinary code edits unless the user explicitly asks for them.
- The current CLI, staged package structure, and config schema are authoritative. Papers, Kaggle notebooks, and older examples are useful context but not a binding implementation spec.

# Practical Notes

- `config.py` maps YAML `global:` into `PipelineConfig.global_`; preserve that pattern rather than renaming the field throughout the codebase.
- `run_experiment.py` handles dataset iteration, summary writing, submission assembly, and experiment registry appends.
- `dataset_fit.py` is the validation-side tuning path; `dataset_predict.py` is the locked test-time inference path.
- `scripts/segmentation/segment_salamanders.py` is the standalone end-to-end salamander segmentation utility.
- There is no single docs index at the repo root. Use `plan.md`, track READMEs, and experiment-local `proposal.md` / `results.md` files for context.

# Reference Links

- AnimalCLEF 2025 first-place paper: https://ceur-ws.org/Vol-4038/paper_251.pdf
- AnimalCLEF 2025 second-place paper: https://ceur-ws.org/Vol-4038/paper_253.pdf
- AnimalCLEF 2026 Kaggle competition overview: https://www.kaggle.com/competitions/animal-clef-2026/overview
- wildlife-tools repository: https://github.com/WildlifeDatasets/wildlife-tools
- wildlife-tools examples: https://github.com/WildlifeDatasets/wildlife-tools/tree/main/examples
- Kornia documentation: https://kornia.readthedocs.io/en/stable/
- WildFusion paper: https://arxiv.org/abs/2408.12934
