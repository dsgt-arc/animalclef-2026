# Proposal: 004-salamander-a0-fusion-confirmation-matrix

**Status**: ready-to-run
**Created**: 2026-03-18
**Author**: Codex

## Objective

- Primary metric: `ari_selected`
- Target scope: `SalamanderID2025` only
- Decision target: confirm the best ARI route after backend-agnostic linear fusion shipped, without confounding optimizer, backend, and channel-set changes

## Hypothesis

The current reviewed Salamander winner is still a strong anchor, but the new backend-aware linear-fusion path may improve it through either a better clustering backend, a better linear optimizer, or a narrow mixed wildlife-plus-Kornia stack. The most likely winner is still a curated stack, not naive all-channel fusion.

## Compare Against

- Competition host baseline: `examples/animalclef-2026-baseline.py`
- Workspace baseline: `experiments/01-baseline/001-baseline-megadescriptor` Salamander `ari_selected=0.1870`
- Previous best-known for target species/stage: `experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision` raw core-4 `matches + platt + powell_linear` grouped 5-fold mean `ari_selected=0.4586`
- Working-knowledge entry to confirm or challenge: `docs/concepts/working-knowledge.md` Salamander core-4 calibrated wildlife fusion entry

## Background

Current reviewed evidence already closes several route questions:

- `SAL-16` fixed the shortlist branch on raw A0 `k300_b300`
- `SAL-20` fixed the raw single-channel route on `matches + platt`
- `SAL-21` established the wildlife core-4 raw `platt + powell_linear` stack as the current Salamander leader at grouped-CV mean `ARI 0.4586`
- `SAL-22` showed naive all-matchers equal-weight fusion is a negative result at grouped-CV mean `ARI 0.3490`

What changed is the implementation:

- weighted linear fusion is now backend-agnostic
- `powell`, `random_dirichlet`, and `differential_evolution` can optimize weights against the selected clustering backend

That creates a new confirmation question, but it should be answered in a staged way that preserves attribution.

## Method

### Approach

Use one materialized grouped-CV pack with five phases:

1. backend and linear-optimizer confirmation on the frozen Salamander winner
2. wildlife-only subset confirmation
3. narrow Kornia add-ons against the wildlife anchor
4. curated mixed-stack finalists with optional learned-fusion challengers
5. final curated-vs-all stress test

### Setup

| Component | Details |
|-----------|---------|
| Data | `SalamanderID2025`, grouped 5-fold CV, nested tuning enabled |
| Compute | 1 GPU per grouped-CV job, moderate fan-out in batches |
| Dependencies | wildlife-tools local matchers, Kornia local matchers, MegaDescriptor global backbone |
| Code | `src/animalclef_pipeline/fusion/`, `src/animalclef_pipeline/stages/fuse_stage.py`, `src/animalclef_pipeline/cluster/`, this experiment pack's materializer |

### Procedure

1. Freeze the reviewed Salamander winner as the comparison anchor.
2. Run the `optimizer_backend` phase first.
3. Carry the winning backend/linear optimizer into `wildlife_subset`, `kornia_addon`, and later phases.
4. Promote only grouped-CV gains over the current best reviewed mean ARI.
5. Leave the full-stack stress test to the end.

### Variables

- **Independent**: clustering backend, linear optimizer, curated wildlife subset, narrow Kornia additions, optional learned fusion, full-stack stress
- **Dependent**: grouped-CV `ari_selected`, Pairwise F1, BCubed F1, cluster profile, runtime
- **Controlled**: raw A0 preprocessing, global model, shortlist branch, score route, calibration method, grouped-CV protocol, seed

## Evaluation

### Primary Metric

| Metric | Description |
|--------|-------------|
| ARI | competition objective and direct promotion gate |

### Secondary Metrics

| Metric | Description |
|--------|-------------|
| Pairwise F1 | pair-level cluster quality |
| BCubed F1 | cluster assignment quality |
| Cluster profile | `n_clusters`, singleton rate, and largest-cluster share |
| Runtime | cost of the richer multichannel stacks |

### Baseline

- Current Salamander grouped-CV leader: wildlife core-4 raw `matches + platt + powell_linear`, mean `ARI 0.4586`
- Strong simple runner-up: wildlife core-4 raw `matches + platt + equal_average`, mean `ARI 0.4039`
- All-matchers negative control: naive full stack equal average, mean `ARI 0.3490`

### Success Criteria

- **Confirm if**: a grouped-CV variant beats the current `0.4586` leader with healthy artifacts and no suspicious cluster collapse
- **Reject if**: the result is flat or worse than the current leader, or only adds runtime without ARI gain

### Decision Rule

- Promote only grouped-CV mean ARI gains over the current reviewed best.
- Treat sub-`0.01` gains as provisional unless fold consistency improves clearly.
- Do not promote a result with artifact-health issues or cluster-collapse signals.

## Limitations

- Later phases depend on earlier phase findings for the cleanest interpretation, even though the configs can be materialized immediately.
- Learned-fusion challengers are higher variance and should not be treated as the first answer to the route question.
