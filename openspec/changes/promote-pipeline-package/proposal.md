## Why

Evan's AnimalCLEF 2026 baseline is a 1766-line monolith at `users/evan/clef-winner/animalclef-2026-pipeline.py` that cannot be imported, tested, or extended by other experiments. Promoting it to a top-level package makes it the shared foundation that all species-specific experiments can plug into without copy-pasting.

## What Changes

- New top-level `pipeline/` package replaces the single-file script
- Split into modules by responsibility: config, data, models, features, matching, retrieval, calibration, clustering, submission
- Single `animalclef run` CLI entrypoint replaces `argparse` module-level globals
- Explicit, addressable caches for global features, local features, and match scores (HDF5 or `.pt` files keyed by model + dataset)
- Model loading decoupled from inference loops so individual stages are independently testable
- `pyproject.toml` with declared dependencies; PACE-compatible venv setup (scratch-based, `UV_PROJECT_ENVIRONMENT`)
- All module-level mutable globals eliminated; config passed explicitly via a typed dataclass

No algorithm changes — behavior must match Evan's script on the same inputs.

## Capabilities

### New Capabilities

- `pipeline-config`: Typed configuration dataclass and CLI (`animalclef run`) with argument parsing and environment-variable fallbacks
- `pipeline-data`: Dataset loading and DataLoader construction (wraps `AnimalCLEF2026`, `SquarePad`, species-split utilities)
- `pipeline-models`: Model registry — loads and caches `MiewID`, `MegaDescriptor` + transforms; decoupled from inference
- `pipeline-global-features`: Global feature extraction with explicit on-disk cache; per-backbone normalization
- `pipeline-local-matching`: Local feature matching (LightGlue branches + Kornia SIFT); per-path image cache; `LocalFeatureStore`
- `pipeline-retrieval`: GPU top-k cosine retrieval; symmetric pair enumeration; neighbor-set construction
- `pipeline-calibration`: LightGBM pair model + per-species isotonic calibration; train/calib split utilities
- `pipeline-clustering`: Leiden and connected-components clustering; `attach_components_to_known`; `make_submission_labels`
- `pipeline-submission`: Submission CSV writer; ARI evaluation helper

### Modified Capabilities

(none — this is a net-new package, no existing specs change)

## Impact

- New directory: `pipeline/` with `src/animalclef/` layout and `pyproject.toml`
- `users/evan/clef-winner/` remains untouched (reference implementation)
- Downstream experiments (`experiment-004`, future turtle/lizard pipelines) can import from `animalclef.*` instead of copy-pasting helpers
- PACE jobs updated to point `UV_PROJECT_ENVIRONMENT` at the new package venv
- No changes to competition data paths or external dependencies
