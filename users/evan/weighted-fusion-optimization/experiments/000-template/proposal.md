# Proposal: [Experiment Name]

**Status**: [proposed | approved | in-progress | completed | abandoned]
**Created**: YYYY-MM-DD
**Author**: [name]

## Objective

- Primary metric: `ARI`
- Target scope: [overall benchmark | species-specific | stage-specific]
- Decision target: [what default or next-step decision this experiment should inform]

## Hypothesis

[What we believe to be true and want to test. Be specific and falsifiable.]

## Compare Against

- Competition host baseline: [path or description]
- Workspace baseline: [path or description]
- Previous best-known for target species/stage: [path or description]
- Working-knowledge entry to confirm or challenge: [path / scope]

## Background

[Why this matters. What concept or observation led to this experiment?]

## Method

### Approach

[High-level description of what we're going to do.]

### Setup

| Component | Details |
|-----------|---------|
| Data | [datasets, splits, preprocessing] |
| Compute | [GPU type, nodes, time estimate] |
| Dependencies | [libraries, pretrained models] |
| Code | [relevant modules in src/] |

### Procedure

1. [Step 1]
2. [Step 2]
3. [Step 3]

### Variables

- **Independent**: [what we're changing]
- **Dependent**: [what we're measuring]
- **Controlled**: [what we're holding constant]

## Evaluation

### Primary Metric

| Metric | Description |
|--------|-------------|
| ARI | Competition objective and primary decision metric |

### Secondary Metrics

| Metric | Description |
|--------|-------------|
| Pairwise F1 | Pair-level clustering quality |
| BCubed F1 | Cluster assignment quality with singleton sensitivity |
| Runtime | Operational cost |
| Cluster profile | Number of clusters, singleton rate, and largest-cluster behavior |

### Baseline

[What we're comparing against. Include specific numbers if known.]

### Success Criteria

- **Confirm if**: [ARI improves over the main comparison target by a meaningful amount]
- **Reject if**: [specific threshold or observation]

### Decision Rule

- Promote this setting only if the ARI gain is real enough to matter for the intended scope.
- If ARI improves but secondary metrics regress, note the tradeoff explicitly rather than hiding it.
- If the result could change a current default, plan the matching update to `docs/concepts/working-knowledge.md` before the run is considered complete.

## Limitations

- [Assumption or constraint 1]
- [Assumption or constraint 2]
