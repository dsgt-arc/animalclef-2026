# `animalclef` — AnimalCLEF 2026 shared pipeline

Shared, importable version of Evan's `clef-winner` baseline. The monolithic
reference script is still at `users/evan/clef-winner/animalclef-2026-pipeline.py`;
this package lifts it into reusable modules so species-specific experiments
can plug into the same pipeline instead of copy-pasting helpers.

Origin: GitHub issue #5 / OpenSpec change `openspec/changes/promote-pipeline-package/`.

## Status

**Phase A (landed).** Package scaffold, pure-logic helpers, Luigi task DAG
(CPU stages wired, GPU stages stubbed with `NotImplementedError`), CLI
entrypoint, unit tests.

**Phase B (next).** Port the GPU stages — feature extraction, local matching,
top-K retrieval, pair scoring — from the reference script.

**Phase C (final).** Integration check: run both the old script and
`animalclef species SeaTurtleID2022` on a 100-image subset and diff the
submission CSVs to confirm byte-identical behaviour.

## Install (PACE cluster)

```bash
export UV_PROJECT_ENVIRONMENT=~/scratch/animalclef-2026/.venv-pipeline
export UV_LINK_MODE=copy
module load cuda/12.6.1
cd pipeline

# CPU-only install (unit tests + CLI smoke).
uv sync

# Add GPU-only deps (local matching + optional DRCT preprocessing) when running the real pipeline.
uv sync --extra gpu
```

Home disk is tight on PACE — keep the venv on scratch. See `AGENTS.md` at the
repo root for the full set of PACE conventions.

## Run

```bash
cd pipeline

# Run the full pipeline for one species.
uv run animalclef species SeaTurtleID2022 \
    --data-root ~/scratch/animalclef-2026/data/animal-clef-2026

# Fit the shared pair model once (useful before production fan-out).
uv run animalclef pair-model \
    --data-root ~/scratch/animalclef-2026/data/animal-clef-2026

# After all species have run, merge into the final submission.
uv run animalclef merge \
    --data-root ~/scratch/animalclef-2026/data/animal-clef-2026
```

Production sbatch flow:

```bash
cd pipeline
bash jobs/submit-production.sh --wait --fresh
```

That wrapper submits a three-stage SLURM DAG:
- `run-pair-model.sbatch`
- one `run-species.sbatch` per species in parallel
- `run-merge.sbatch`

It also writes per-job timing summaries under `${ARTIFACTS_DIR}/job_summaries/`.

Config values come from `species_config.yaml`; CLI flags override them.

## Architecture

```
PreprocessSplitImages* ─► ExtractGlobalFeatures ──┐
                                                    ├── TopKRetrieval ──┐
PreprocessSplitImages* ─► ExtractGlobalFeatures ──┘                    │
                (optional; per split)                                  ├── RunLocalMatching
        (per backbone)                                                 │
                                              │         │
                                              │         ▼
                                              │    FitPairModel ── ScorePairs ── ClusterSpecies ── BuildSpeciesSubmission
                                              │                                                             │
                                              └─────────────────────────────────────────────────────────────┴── MergeSubmission
```

`PreprocessSplitImages` is optional and only appears when `preprocess_steps`
are configured for a species.

Example config:

```yaml
species:
  SeaTurtleID2022:
    preprocess_steps:
      - op: drct_upscale
        min_shorter_side: 128
        target_shorter_side: 128
        max_input_dim: 1024
```

The built-in preprocessing registry currently supports:
- `upscale`: deterministic resize-based upsampling to a minimum shorter side
- `drct_upscale`: model-backed DRCT x4 super-resolution, triggered only below a threshold

Each box is a `luigi.Task`. Luigi checks `task.output()` before running: if
the file already exists, the task skips. That means **the outputs ARE the
cache** — you restart a stage by deleting its artefact.

## Restarting just one stage

To re-run clustering with different thresholds:

```bash
rm -rf artifacts/SeaTurtleID2022/clustering/
rm -rf artifacts/SeaTurtleID2022/submission/
uv run animalclef species SeaTurtleID2022 --data-root ...
# Only ClusterSpecies + BuildSpeciesSubmission re-run.
```

Task → output mapping:

| Task | Output (under `artifacts/{species}/`) |
|---|---|
| `ExtractGlobalFeatures` | `features/{backbone}_{split}.pt` |
| `TopKRetrieval` | `retrieval/knn_{backbone}.npz` |
| `RunLocalMatching` | `matching/local_scores.parquet` |
| `FitPairModel` | `calibration/pair_model.pkl`, `calibration/iso_map.pkl` |
| `ScorePairs` | `calibration/scored_pairs.parquet` |
| `ClusterSpecies` | `clustering/labels.npy`, `clustering/comp_attach.json` |
| `BuildSpeciesSubmission` | `submission/species_submission.csv` |
| `MergeSubmission` | `{artifact_root}/submission.csv` (not species-scoped) |

Luigi's local scheduler makes the full graph parallel across species: GPU
tasks serialise via `resources = {"gpu": 1}`, CPU tasks (calibration,
clustering, submission) run in parallel up to `--workers`.

## Test

```bash
cd pipeline

# CPU-only unit tests (fast; runs in a few seconds).
uv run pytest

# GPU integration tests (requires CUDA; rarely needed for PRs).
uv run pytest -m gpu
```

The default `pytest` config skips tests marked `@pytest.mark.gpu`.

## Where to add your contribution

| Goal | File | Pattern |
|---|---|---|
| **New species** | `src/animalclef/species/<name>.py` | Subclass the task(s) you want to override and add an entry to the `registry` dict in `species/base.py::get_species_task`. `species/lizard.py` is the minimal override template; `species/sea_turtle.py` is the pass-through stub template. |
| **New global backbone** | `src/animalclef/models.py` | Add a `<Name>Wrapper` nn.Module, extend `get_model()`'s `if/elif` chain, add preprocessing stats to `MODEL_PREPROCESS`, append to `BACKBONE_NAMES` in `tasks/base.py`. |
| **New local-match branch** | `src/animalclef/tasks/matching.py` | Subclass the pattern used by `OfficialLightGlueBranch`; add its identifier to `active_local_branches` in `species_config.yaml`. |
| **New clustering method** | `src/animalclef/tasks/clustering.py` | Add a `cluster_test_pairs_<method>()` function; register in `cluster_test_pairs()` dispatcher. |
| **New preprocessing stage** | `src/animalclef/tasks/preprocessing.py` | Add a step handler to the preprocessing registry, then let `ExtractGlobalFeatures` / `RunLocalMatching` consume the shared manifest automatically. |
| **New pair feature** | `src/animalclef/tasks/calibration.py` | Extend `build_pair_df`; default it to 0 in `ensure_feature_cols`; unit-test in `tests/test_calibration.py`. |
| **New config knob** | `pipeline/species_config.yaml` | Add to `defaults:` and/or per-species overrides; document in the file's inline comments; thread through via `_load_species_config` in `cli.py`. |

Every new pure-logic helper should get a unit test under `tests/` — the
testing pattern is to fixture small DataFrames in `conftest.py` and assert
behaviour without touching CUDA or real datasets.

## Module map

```
pipeline/
├── pyproject.toml
├── species_config.yaml          # global defaults + per-species overrides
├── src/animalclef/
│   ├── __main__.py              # entry: animalclef
│   ├── cli.py                   # Typer app; species / merge subcommands
│   ├── data.py                  # SquarePad, DataLoader, split helpers
│   ├── models.py                # MiewIDWrapper, MegaDescriptorWrapper, cache
│   ├── tasks/                   # Luigi DAG + pure-logic helpers
│   │   ├── base.py              # BaseTask, species constants
│   │   ├── features.py          # ExtractGlobalFeatures (GPU)
│   │   ├── matching.py          # RunLocalMatching + LightGlue branches (GPU)
│   │   ├── preprocessing.py     # Optional cached image preprocessing stage
│   │   ├── retrieval.py         # TopKRetrieval + pair enumeration
│   │   ├── calibration.py       # FitPairModel, ScorePairs + pair builders
│   │   ├── clustering.py        # ClusterSpecies + Leiden, CC, attach helpers
│   │   └── submission.py        # BuildSpeciesSubmission, MergeSubmission
│   └── species/                 # per-species overrides
│       ├── base.py              # get_species_task factory
│       ├── sea_turtle.py        # FBCNN + DRCT preprocessing (Phase B)
│       └── lizard.py            # discovery-only: skip known-id attach
└── tests/                       # pytest suite; CPU-only by default
    ├── conftest.py              # fixtures: tiny_pair_df, cluster_cfg, small_knn
    ├── test_data.py
    ├── test_models.py
    ├── test_retrieval.py
    ├── test_calibration.py
    ├── test_clustering.py
    ├── test_submission.py
    └── test_tasks.py            # Luigi DAG wiring + output paths
```
