# AnimalCLEF 2026 submission tracking

This directory tracks how local dev-benchmark measurements relate to Kaggle public scores.

## Purpose

The fast local dev benchmark is the inner loop for experimentation, but its usefulness depends on how well it correlates with Kaggle scores. This table records both sides for each meaningful submission.

## Current convention

For each tracked submission, record:

- git commit used for the submission
- Kaggle submission description and public score
- local dev evaluation **using the production config** (`pipeline/species_config.yaml`)
- the exact dev split used for that local measurement
- major production runtime numbers from the fanout pipeline

## Current dev anchor

The current local anchor uses:

- `CONFIG_PATH=pipeline/species_config.yaml`
- `DEV_FRACTION=0.08`
- `SPECIES_FRACTIONS_JSON={"LynxID2025":0.08,"SalamanderID2025":0.015,"SeaTurtleID2022":0.018}`
- Texas uses the committed smaller floor in the dev builder

Run command from repo root:

```bash
CONFIG_PATH=$(realpath pipeline/species_config.yaml) \
PROFILE_SUMMARY_PATH=$(realpath users/anthony/experiments/animalclef2026-tracking/<date>-prod-config-on-dev-summary.json) \
ARTIFACTS_DIR=$(realpath -m ~/scratch/animalclef-2026/artifacts/<run-name>) \
DEV_FRACTION=0.08 \
SPECIES_FRACTIONS_JSON='{"LynxID2025":0.08,"SalamanderID2025":0.015,"SeaTurtleID2022":0.018}' \
sbatch --wait pipeline/jobs/run-dev-profile.sbatch 0.08 42
```

## Files

- `submission_tracking.csv` — append-only tracking table
- `2026-04-18-prod-config-on-dev-summary.json` — first production-config local dev anchor for the current pipeline submission family
