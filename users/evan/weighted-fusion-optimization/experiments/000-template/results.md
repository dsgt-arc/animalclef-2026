# Results: [Experiment Name]

**Status**: `pending | valid | stale | invalidated`
**Date Completed**: YYYY-MM-DD
**Author**: [name]
**Decision Impact**: [adopt | keep as diagnostic | reject | rerun | superseded]

## Summary

[2-4 sentence ARI-first summary of what happened, what changed, and whether the result should affect future experiments.]

## Compare Against

- Competition host baseline: [path or description, with ARI if available]
- Workspace baseline: [path or description, with ARI if available]
- Previous best-known for target species/stage: [path or description, with ARI if available]

## Key Metrics

### Primary Metric

| Scope | ARI | Delta vs main compare target | Notes |
|------|-----|-------------------------------|-------|
| [dataset or aggregate] | [value] | [value] | [notes] |

### Secondary Metrics

| Scope | Pairwise F1 | BCubed F1 | Other | Notes |
|------|-------------|-----------|-------|-------|
| [dataset or aggregate] | [value] | [value] | [value] | [notes] |

## Reproducibility

| Field | Value |
|------|-------|
| Config path | [path] |
| Output dir | [path] |
| Registry path | [path] |
| Job ID(s) | [value] |
| Dataset scope | [value] |
| Split strategy / fold | [value] |
| Seed | [value] |
| Runtime | [value] |

## Artifact Validity Checks

- Log health: [searched for Traceback / ERROR / Exception?]
- Partial-dataset caveat: [yes/no and effect]
- Submission / summary integrity: [checked row counts, presence of summary.json, etc.]
- Reused outputs or stale artifacts: [yes/no]
- Status contract integrity: [checked `_status/final.json`, `_status/review_bundle.json`, and completion sentinel files?]
- Trust level: [why this should or should not be used for decision-making]

## Pipeline QA

- Config/registry consistency: [did the executed config match the intended config and recorded registry entry?]
- Evaluation protocol issues: [any split leakage risk, label mismatch, dataset-scope confusion, or threshold-selection caveat]
- Implementation concerns: [warnings, suspicious behavior, or reasons the pipeline logic may need review]
- Error summary: [none, or concise list of concrete issues found]

## Analysis

[Explain the result in enough detail to justify the decision. Focus on ARI first, then explain secondary tradeoffs, confounders, and likely causes.]

## Knowledge Update

- Working-knowledge change required: [yes/no]
- If yes: [state the exact claim/table row that should be added, revised, marked stale, or invalidated]
- If no: [state why this result does not change current best-known guidance]

## Artifacts

| Type | Location |
|------|----------|
| Config(s) | [path] |
| Summary | [path] |
| Status bundle | [path to `_status/`] |
| Logs | [path] |
| Registry | [path] |
| Other | [path] |

## Next Steps

- [next action 1]
- [next action 2]
- [next action 3]
