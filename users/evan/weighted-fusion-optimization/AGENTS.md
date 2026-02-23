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
please review my experiments, why do I have so many clusters for salamanders in each experiment? is there anything wrong in my src/ code? use the web for documentation for wildlife-tools and kornia, as well
  as the examples. I am following what the first place winners did last year (different competition metric,, this year its clustering.
This `AGENTS.md` applies to:

- `/users/evan/weighted-fusion-optimization`

This workspace implements and evaluates a weighted-fusion clustering pipeline for AnimalCLEF 2026. The `examples/` folder contains Kaggle-derived reference scripts and should be treated as reference context, not production pipeline code.

# First-Read Context

When starting work in this subdirectory, read these first:

1. `plan.md` (initial technical plan and design intent)
2. `src/animalclef_pipeline/main.py` (end-to-end orchestrator)
3. `experiments/salamander/README.md` (active sweep map)
4. `experiments/000-template/{proposal.md,config.yaml,train.sbatch,results.md}` (experiment template contract)

# Project Layout

- `src/animalclef_pipeline/`
  - `main.py`: calibration -> validation tuning -> test prediction workflow
  - `config.py`: dataclass config schema and YAML loading (`global` maps to `global_`)
  - `features_global.py`: global descriptor setup (`miewid-msv3`, optional MegaDescriptor, optional hflip TTA)
  - `local_wildlife_tools.py`: wildlife-tools local matcher channels
  - `local_kornia.py`: Kornia local matcher channels
  - `retrieval.py`: KNN graph and top-B candidate pruning
  - `fusion.py`: global/local fusion and Powell weight optimization
  - `cluster_agglo.py`: agglomerative clustering backend and threshold tuning
  - `data.py`, `calibration.py`, `io_submission.py`, `eval.py`, `utils.py`: data loading, isotonic calibration, submission IO, metrics, helpers
- `experiments/`
  - Top-level single-run experiments (`000-template`, `002-seaturtle-only`, `003-lizard-only`)
  - `salamander/` contains most ablation sweeps with array-based `train.sbatch` scripts and per-run configs
- `docs/animalclef2026_species_overview.md`: dataset composition and modeling implications
- `examples/`: Kaggle starter and ensemble reference scripts

# Environment And Cluster Constraints

- Home disk is limited. Do not create large caches/venvs on home.
- Before interactive `uv run` or `uv sync`, set:

```bash
export UV_PROJECT_ENVIRONMENT=~/scratch/animalclef-2026/.venv
export UV_LINK_MODE=copy
```

- For SLURM jobs, keep:
  - `UV_PROJECT_ENVIRONMENT="${TMPDIR}/${SLURM_JOB_ID}/.venv"` when available
  - `HF_HOME` and `TORCH_HOME` on scratch
- Use short `TMPDIR` paths (for example `/tmp/animalclef-${USER}-${SLURM_JOB_ID}`) to avoid `AF_UNIX path too long` multiprocessing failures.

# Standard Run Commands

Single config run:

```bash
uv run python -m animalclef_pipeline.main \
  --config experiments/000-template/config.yaml \
  --output-dir experiments/000-template/artifacts
```

Sweep runs (recommended on cluster) use each experiment's `train.sbatch`, for example:

```bash
sbatch experiments/salamander/005-retrieval-graph-sweep/train.sbatch
```

# Experiment Workflow Contract

1. Start from `experiments/000-template/`.
2. Create/update `proposal.md` before running a new experiment.
3. Keep configs in experiment-local `config.yaml` or `configs/*.yaml`.
4. Keep outputs isolated under that experiment's `artifacts/` subtree.
5. After run completion, write concrete metrics and conclusions to `results.md`.
6. Preserve reproducibility fields: job IDs, config key, output paths.

# Output Contract (Pipeline)

Expected artifacts per dataset run include:

- `calib_*.pkl`, `*_knn_indices.npy`, `*_knn_scores.npy`
- `clusters.csv`
- `diagnostics.json`

Run-level outputs include:

- `summary.json`
- `submission.csv`

If `data.datasets` is partial, missing rows in `submission.csv` are filled with `cluster_error_0` by design. This is for partial debugging runs and is not appropriate for final full-dataset submission.

# Known Behavior And Pitfalls

- `TexasHornedLizards` has no labeled train split locally; calibration/validation tuning will often be skipped.
- `local.use_ransac_collector=true` can trigger OpenCV empty-model failures in wildlife-tools channels on salamanders. Most salamander sweeps use `false` for stability.
- `wt_superpoint_lg` is sensitive but often important; do not remove by default without a targeted ablation.
- `retrieval.b` materially changes quality/runtime tradeoff because local matching is restricted to top-B shortlist edges.
- `powell_linear` fusion outperformed equal-average fusion in recorded salamander sweeps.

# Current Salamander Defaults From Completed Sweeps

Use these as starting points, then re-validate with your experiment objective:

- `global.primary_model: miewid-msv3`
- `global.secondary_model: null`
- `global.tta_hflip: false`
- `fusion.method: powell_linear`
- `local.use_ransac_collector: false`
- Keypoint budgets: `local_max_kp=1024`, `kornia_max_kp=2048`
- Retrieval:
  - balanced default: `k=200, b=50, mutual_knn=true`
  - recall-leaning option: `k=200, b=100, mutual_knn=true`

# Editing Guidance

- Prefer changing code under `src/animalclef_pipeline/` and experiment configs under `experiments/...`.
- Avoid hand-editing generated artifacts (`artifacts/`, `.npy`, `.pkl`, run logs).
- Keep Kaggle reference scripts in `examples/` as external baselines; do not refactor production code around notebook-style assumptions.
- For major behavioral or architectural code changes, follow OpenSpec workflow at repository root.

# Reference Links

- AnimalCLEF 2025 first-place paper (different competition metric): https://ceur-ws.org/Vol-4038/paper_251.pdf
- AnimalCLEF 2025 second-place paper: https://ceur-ws.org/Vol-4038/paper_253.pdf
- wildlife-tools repository: https://github.com/WildlifeDatasets/wildlife-tools
- wildlife-tools examples: https://github.com/WildlifeDatasets/wildlife-tools/tree/main/examples
- Kornia documentation: https://kornia.readthedocs.io/en/stable/
- WildFusion paper: https://arxiv.org/abs/2408.12934
- AnimalCLEF 2026 Kaggle competition overview: https://www.kaggle.com/competitions/animal-clef-2026/overview
