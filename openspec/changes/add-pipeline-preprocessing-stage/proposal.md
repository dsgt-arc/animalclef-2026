# Change: Add modular image preprocessing stage to the AnimalCLEF pipeline

## Why
We want to integrate optional image upscaling into the shared `pipeline/` codebase without hard-coding a single species-specific experiment path. The pipeline currently assumes raw dataset images flow directly into global feature extraction and local matching. That makes it awkward to insert image-level preprocessing such as conditional upscaling for low-resolution sea turtle images.

A modular preprocessing stage lets us:
- enable preprocessing per species via config,
- reuse the same preprocessed images across feature extraction and local matching,
- keep the default pipeline unchanged when preprocessing is disabled,
- add stronger backends later (for example DRCT or JPEG cleanup) without rewriting the DAG.

## What Changes
- Add a new optional preprocessing task that materializes per-split preprocessed images and a manifest.
- Add a config-driven preprocessing registry with an initial `upscale` operation.
- Thread preprocessing outputs into global feature extraction and local matching when enabled.
- Keep retrieval, calibration, clustering, and submission stages unchanged.
- Document the new config knobs and task placement in the pipeline README.

## Impact
- Affected specs: new `pipeline-preprocessing` capability
- Affected code: `pipeline/src/animalclef/tasks/`, `pipeline/src/animalclef/data.py`, config/docs/tests
- Default behavior remains unchanged unless preprocessing is explicitly configured
