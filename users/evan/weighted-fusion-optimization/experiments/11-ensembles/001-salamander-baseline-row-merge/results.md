# Results: Salamander Baseline Row Merge

**Status**: `pending`
**Date Completed**: not run
**Author**: Codex
**Decision Impact**: keep as workflow

## Summary

This folder currently materializes the Kaggle submission assembly workflow for Salamander-only leaderboard probes. No new Kaggle submission was launched in this task. The change is operational: it adds a documented row-merge path so the non-Salamander rows can stay frozen to the reviewed full baseline submission.

## Compare Against

- Full baseline submission: `experiments/11-ensembles/001-salamander-baseline-row-merge/configs/001-baseline-megadescriptor-submission.yaml`
- Salamander candidate source: `experiments/10-species-specialized/003-salamander-anchor-challengers/`

## Reproducibility

| Field | Value |
|------|-------|
| Workflow README | `experiments/11-ensembles/001-salamander-baseline-row-merge/README.md` |
| Launcher | `experiments/10-species-specialized/003-salamander-anchor-challengers/run_submission_triplet.sbatch` |
| Merge script | `experiments/11-ensembles/001-salamander-baseline-row-merge/scripts/merge_species_submission_rows.py` |
| Kaggle submission IDs | none |
| Output dir | `experiments/11-ensembles/001-salamander-baseline-row-merge/artifacts/` |

## Artifact Validity Checks

- Log health: not applicable; no run yet
- Partial-dataset caveat: Salamander-only candidate runs are partial by design and must be merged before upload
- Trust level: workflow-only until real merged submissions exist

## Knowledge Update

- Working-knowledge change required: no
- If no: this does not establish a new model result; it only adds a safer submission assembly path

## Next Steps

- Run the `salamander-anchor-le448-kp1536-submission.yaml` candidate
- Merge its Salamander rows into the frozen full baseline submission
- Repeat for `salamander-anchor-le448-kp1536-rawavg-submission.yaml`
