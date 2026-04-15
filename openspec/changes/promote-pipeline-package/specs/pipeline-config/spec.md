## ADDED Requirements

### Requirement: Typed pipeline configuration dataclass
The system SHALL provide a `PipelineConfig` dataclass in `animalclef.config` that holds all runtime parameters with typed fields and defaults matching Evan's script constants. No mutable module-level globals shall exist outside this dataclass.

#### Scenario: Default config construction
- **WHEN** `PipelineConfig()` is called with no arguments
- **THEN** the instance has `root_dir` defaulting to `$ANIMALCLEF_ROOT` or `./data`, `output_csv` defaulting to `$ANIMALCLEF_OUTPUT` or `submission.csv`, `cache_dir` defaulting to `$ANIMALCLEF_CACHE` or `./cache`, `device` auto-detected from `torch.cuda.is_available()`, and all batch/worker/AMP settings matching the original A100-tuned defaults

#### Scenario: Environment variable override
- **WHEN** `ANIMALCLEF_ROOT=/scratch/data` is set in the environment
- **THEN** `PipelineConfig().root_dir` equals `/scratch/data`

### Requirement: CLI entrypoint `animalclef run`
The package SHALL expose an `animalclef run` CLI entrypoint (via `[project.scripts]` in `pyproject.toml`) that parses arguments into a `PipelineConfig` and runs the full pipeline.

#### Scenario: Run with explicit root dir
- **WHEN** `animalclef run --root-dir /data/animal-clef-2026 --output submission.csv` is executed
- **THEN** the pipeline runs to completion and writes `submission.csv`

#### Scenario: Help text available
- **WHEN** `animalclef run --help` is executed
- **THEN** the command exits 0 and prints all configurable options with their defaults

### Requirement: PACE-compatible package setup
The `pyproject.toml` SHALL declare all runtime dependencies (including `torch`, `timm`, `transformers`, `lightgbm`, `leidenalg`, `lightglue`, `kornia`, `wildlife-datasets`, `igraph`) and SHALL NOT pin a venv path — that is controlled by `UV_PROJECT_ENVIRONMENT` at job time.

#### Scenario: Install on PACE scratch venv
- **WHEN** `UV_PROJECT_ENVIRONMENT=~/scratch/venvs/animalclef uv sync` is run in `pipeline/`
- **THEN** all dependencies install without error and `animalclef run --help` works
