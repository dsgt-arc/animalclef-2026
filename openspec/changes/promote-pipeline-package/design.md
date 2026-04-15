## Context

Evan's `users/evan/clef-winner/animalclef-2026-pipeline.py` is a 1766-line, single-file script that runs the full AnimalCLEF 2026 pipeline end-to-end. It cannot be imported as a library: all state lives in module-level globals, model loading is entangled with inference, and caches are implicit side effects of `main()`. Other experiments must copy-paste helpers to reuse them.

The target state is a `pipeline/` package at the repo root with `src/animalclef/` layout, Luigi task DAG for orchestration, per-species customization via task subclassing, and a Typer CLI. This follows the pattern already established in `users/anthony/experiments/004-wildfusion-pipeline/`.

Constraints:
- PACE cluster: scratch-based venv (`UV_PROJECT_ENVIRONMENT`), `HF_HOME` on scratch, `module load cuda/12.6.1`, `torch<2.7`
- Zero algorithm changes — this is a refactor pass only
- Original script stays untouched as the reference implementation
- Luigi workers spawn via `multiprocessing` — CUDA cannot reinitialize in forked subprocesses; start method must be `"spawn"`

## Goals / Non-Goals

**Goals:**
- Importable package: `from animalclef.models import get_model` works in notebooks and tests
- Luigi task DAG: each stage is a `luigi.Task`; output files serve as the cache; tasks skip automatically if outputs exist
- Per-species customization: species-specific task subclasses in `animalclef/species/` override or extend the base task graph without touching shared code
- Data parallelism across species: CPU-bound tasks (calibration, clustering) run in parallel across species; GPU tasks serialize via `resources = {"gpu": 1}`
- Per-species YAML config: `species_config.yaml` holds defaults + per-species overrides; CLI flags take highest precedence
- `animalclef species <name>` and `animalclef merge` Typer CLI subcommands
- PACE-compatible `pyproject.toml` and sbatch template
- Unit tests for pure-logic helpers (pair building, calibration split, clustering, submission formatting)

**Non-Goals:**
- Changing any algorithm (retrieval, matching, calibration, clustering)
- Improving ARI scores
- Adding new species or backbones
- Hydra/OmegaConf config
- Replacing `lightgbm` with another pair model
- Luigi central scheduler (local scheduler is sufficient for single-node PACE jobs)

## Decisions

### D1: `src/` layout

Use `pipeline/src/animalclef/` rather than `pipeline/animalclef/`.

**Rationale**: `src/` layout prevents the package from being accidentally imported before install, catching missing `pyproject.toml` entries early. It's the modern Python standard.

**Alternative considered**: flat layout — simpler but causes subtle import shadowing when running from the repo root.

### D2: Luigi task DAG replaces the explicit cache API

Each pipeline stage is a `luigi.Task` subclass. The task's `output()` method returns a `luigi.LocalTarget` pointing to an artifact file. Luigi's built-in `complete()` check (output file exists?) handles cache invalidation — no custom `save_features`/`load_features` API is needed.

**Rationale**: Luigi's output-as-cache model is already proven in experiment-004. It's simpler than a bespoke cache API and gives dependency tracking for free. Re-running with a different clustering threshold only re-runs the clustering task, not feature extraction.

**Alternative considered**: Custom `.pt` + `.parquet` cache API (original D3) — works but duplicates what Luigi already provides and requires manual cache invalidation logic.

### D3: Per-species YAML config, not a monolithic `PipelineConfig` dataclass

A `species_config.yaml` at the package root holds global defaults and per-species overrides (same structure as experiment-004's `species_config.yaml`). Luigi task parameters are populated by merging defaults → species overrides → CLI flags.

```yaml
defaults:
  shortlist_B: 50
  active_local_branches: [lg_superpoint, lg_disk]
  clustering_method: leiden
  min_edge_prob: 0.5

species:
  SeaTurtleID2022:
    shortlist_B: 100
    active_local_branches: [lg_superpoint]
  TexasHornedLizards:
    clustering_method: cc   # discovery-only, no known identities
```

**Rationale**: Per-species tuning is a first-class need (different image counts, identity counts, preprocessing). A flat dataclass can't express per-species overrides cleanly. YAML + Luigi parameters is the pattern already established in this repo.

**Alternative considered**: Pydantic model with per-species override dicts — adds a dep and doesn't integrate naturally with Luigi's parameter system.

### D4: Typer CLI matching experiment-004 pattern

Use `typer` for the CLI with subcommands:
- `animalclef species <name> --data-root ... --artifact-root ...` — run full pipeline for one species
- `animalclef merge --data-root ... --artifact-root ...` — merge per-species results into `submission.csv`

`multiprocessing.set_start_method("spawn", force=True)` is called at CLI entry to prevent CUDA reinitialization errors when Luigi forks worker processes.

**Rationale**: `typer` is already a dep in experiment-004 and produces better help text than `argparse`. The `spawn` start method is a hard requirement for CUDA + Luigi multi-worker — experiment-004 already hit this bug.

**Alternative considered**: `argparse` — avoids a new dep but is already superseded in this codebase.

### D5: Module structure — `tasks/` + `species/` + shared helpers

```
animalclef/
├── tasks/
│   ├── base.py          # BaseTask, species constants, output_path helper
│   ├── features.py      # ExtractGlobalFeatures (resources = {"gpu": 1})
│   ├── matching.py      # RunLocalMatching (resources = {"gpu": 1})
│   ├── retrieval.py     # TopKRetrieval (resources = {"gpu": 1})
│   ├── calibration.py   # FitPairModel
│   ├── clustering.py    # ClusterSpecies, AttachKnownIdentities
│   └── submission.py    # BuildSpeciesSubmission, MergeSubmission
├── species/
│   ├── base.py          # get_species_task() factory; default task graph
│   ├── sea_turtle.py    # adds FBCNN → DRCT preprocessing before ExtractGlobalFeatures
│   └── lizard.py        # skips AttachKnownIdentities (discovery-only)
├── models.py            # get_model(), MiewIDWrapper, MegaDescriptorWrapper, transforms
├── data.py              # SquarePad, load_dataset, make_loader, split helpers
├── cli.py               # Typer app, _build() helper, _load_species_config()
└── __main__.py          # entry: app()
```

**Rationale**: `tasks/` separates Luigi orchestration from shared algorithmic helpers (`models.py`, `data.py`). `species/` isolates per-species overrides so the task modules stay species-agnostic. This mirrors experiment-004's `tasks/` + `builders.py` split.

### D6: GPU task serialization via Luigi resources

All tasks that use GPU set `resources = {"gpu": 1}`. The CLI sets the global GPU resource budget to 1 before calling `luigi.build()`. CPU-only tasks (calibration, clustering, submission merge) run in parallel across species when `--workers > 1`.

**Rationale**: Prevents OOM from multiple species' feature extraction running simultaneously on a single A100. CPU tasks are cheap and benefit from parallelism.

## Risks / Trade-offs

- **Behavioral divergence**: The refactor may silently change behavior if module-level side effects in the original script are load-order-dependent. Mitigation: run both scripts on a 100-image subset and assert identical submission CSVs before declaring done.
- **Spawn start method breaks interactive use**: `set_start_method("spawn")` must be called before any CUDA initialization. Importing the CLI module in a Jupyter notebook that already has CUDA initialized will fail. Mitigation: guard the call with `if __name__ == "__main__"` or only set it in the CLI entry path.
- **Luigi parameter explosion**: As per-species overrides grow, the task parameter lists become long. Mitigation: keep per-species config in YAML (not as Luigi parameters) and pass it as a single `config_path` + `species` parameter pair.
- **Test coverage gap**: GPU stages are integration-only. Mitigation: unit-test pure-logic helpers in `models.py`, `data.py`, `calibration.py`, `clustering.py`, `submission.py`; mark Luigi task tests as integration tests requiring `--gpu` marker.

## Migration Plan

1. Create `pipeline/` scaffold: `pyproject.toml`, `src/animalclef/`, `species_config.yaml`.
2. Port shared helpers first (leaf modules with no Luigi deps): `data.py` → `models.py`.
3. Port task modules in dependency order: `features.py` → `matching.py` → `retrieval.py` → `calibration.py` → `clustering.py` → `submission.py`.
4. Implement `species/` overrides for sea turtle and lizard.
5. Wire CLI in `cli.py` + `__main__.py`.
6. Integration check: run `animalclef species SeaTurtleID2022` on 100-image subset; diff submission CSV against original script output.
7. Update PACE sbatch template.

## Open Questions

- Should `animalclef tune` (wrapping `tune_species_cfg`) be a CLI subcommand in this change, or deferred? → **Defer**: restructuring pass only.
- Artifact root default: `~/scratch/animalclef-2026/artifacts/` vs `./artifacts`? → Use `$ANIMALCLEF_ARTIFACTS` env var, defaulting to `./artifacts` so it works off-cluster.
