---
name: "Kaggle: Submit"
description: "Submit the latest experiment CSV to AnimalCLEF 2026."
category: Kaggle
tags: [kaggle, submit, experiment]
---

# Kaggle Submission Command

Submit an experiment result from `users/evan/animalclef2026/experiments` to Kaggle.

## Arguments
- `$ARGUMENTS` - Experiment ID (for example, `001-megadesc-cc`)

## Instructions

1. Resolve the experiment directory:
   ```bash
   EXPERIMENT_DIR="users/evan/animalclef2026/experiments/$ARGUMENTS"
   ```
   If it does not exist, stop and report the available experiment directories.

2. Locate the newest submission file from that experiment:
   ```bash
   SUBMISSION_CSV=$(ls -1t "$EXPERIMENT_DIR"/artifacts/*/submission/submission.csv | head -n 1)
   ```
   If no file is found, stop and report that the experiment must produce `artifacts/<run_id>/submission/submission.csv` first.

3. Submit to the competition:
   ```bash
   kaggle competitions submit -c animal-clef-2026 -f "$SUBMISSION_CSV" -m "$ARGUMENTS submission"
   ```

4. Check recent submissions:
   ```bash
   kaggle competitions submissions -c animal-clef-2026
   ```

5. Report back with:
   - Experiment ID
   - Submitted file path
   - Submit command result (success/failure)
   - Latest submission status and public score (if available)
