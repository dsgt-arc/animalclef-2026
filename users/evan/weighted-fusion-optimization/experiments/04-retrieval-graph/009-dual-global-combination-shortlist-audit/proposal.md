# Proposal: 009-dual-global-combination-shortlist-audit

**Status**: `approved`
**Created**: 2026-03-20
**Author**: Codex

## Objective

- Primary metric: same-ID shortlist pair recall at `B = 300`
- Target scope: stage-specific retrieval audit
- Decision target: whether combining `megadescriptor-l-384` and `miewid-msv3` improves shortlist coverage over the single-model controls, and whether equal-weight similarity fusion or concatenated embeddings is the better dual-global rule.

## Hypothesis

A dual-global retrieval branch may recover complementary same-ID neighbors that each single backbone misses, especially on Lynx and Salamander. Equal-weight similarity fusion should be the safer default because the two model spaces are heterogeneous, but raw-block concatenation may still improve recall if one model's embedding magnitudes encode useful ranking signal that late fusion discards.

## Compare Against

- Competition host baseline: [animalclef-2026-baseline.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/examples/animalclef-2026-baseline.py)
- Workspace retrieval anchor: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/008-global-backbone-shortlist-coverage-audit/results.md)
- Workspace preprocessing anchors: [working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md)
- Working-knowledge entry to confirm or challenge: Lynx backbone/preprocessing and Salamander global preprocessing entries in [working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md)

## Background

RET-01 showed that no single backbone dominates across all species: `MiewID` wins Lynx retrieval and remains the strongest Salamander retrieval-only challenger, while `MegaDescriptor` keeps the SeaTurtle coverage ceiling. The repo already supports `primary_model + secondary_model` late fusion in the global stage, so the next retrieval question is whether combining Mega and Miew helps, and whether raw embedding concatenation behaves differently enough from late fusion to be worth carrying forward.

## Method

### Approach

Run the same shortlist-coverage audit used in RET-01, but compare four variants per species:

1. `megadescriptor-l-384` only
2. `miewid-msv3` only
3. dual-global `megadescriptor + miew` with equal-weight similarity fusion
4. dual-global `megadescriptor + miew` with concatenated embeddings

The experiment uses the current best species-specific preprocessing controls that are defensible from reviewed evidence:

- `SalamanderID2025`: `sam3_masked_rgb_square_pad` with no TTA so the experiment cleanly answers the missing RET-01 question about Miew on the current best Salamander global preprocessing base
- `LynxID2025`: `crop_black + hflip`, which is the strongest tested crop-black retrieval branch from RET-01 phase-2
- `SeaTurtleID2022`: raw / no preprocessing, matching the current SeaTurtle control context

### Setup

| Component | Details |
|-----------|---------|
| Data | `full_labeled_train` labeled subsets for `SalamanderID2025`, `LynxID2025`, and `SeaTurtleID2022`; one species per config |
| Compute | 12 single-GPU array tasks, default `%4` concurrency, `--mem=32G` |
| Dependencies | existing MegaDescriptor, MiewID, SAM3 preprocessing, and wildlife-tools embedding stack already in the workspace |
| Code | experiment-local audit script copied from RET-01 and extended for dual-global combination modes |

### Procedure

1. For each species, run single-model Mega and Miew controls under the pinned preprocessing setting.
2. Run the same species/preprocessing setup with both models enabled and `combine_mode=similarity_fuse`.
3. Run the same dual-model setup with `combine_mode=concat`, defined as concatenating the per-model TTA-fused embedding blocks and applying a single L2 normalization only after concatenation.
4. Compare same-ID pair recall, pair precision, `mAP`, and missing-pair counts against both single-model controls.

### Variables

- **Independent**: backbone set (`Mega`, `Miew`, `Mega+Miew`), dual-global combination rule (`similarity_fuse` vs `concat`), species-specific preprocessing fixture
- **Dependent**: same-ID pair recall / precision at audited `B`, `mAP@10/100/300`, mean query recall, and missing true-pair counts
- **Controlled**: `k=300`, `b=300`, `mutual_knn=true`, `rerank=none`, `seed=42`, `protocol=full_labeled_train`, local matching disabled

## Evaluation

### Primary Metric

| Metric | Description |
|--------|-------------|
| Same-ID shortlist pair recall at `B = 300` | Best proxy here for whether the retrieval branch hands enough true pairs to later stages |

### Secondary Metrics

| Metric | Description |
|--------|-------------|
| `mAP@10`, `mAP@100`, `mAP@300` | Ranking quality at shortlist-relevant cutoffs |
| Mean query recall | Query-side recovery of positives |
| Missing true-pair counts | Operational view of what later local matching can never recover |
| Artifact health | Log warnings, partial-dataset caveats, and status-bundle false positives |

### Baseline

RET-01 phase-2 is the main comparison anchor. The new experiment should only be considered useful if the dual-global mode beats both matched single-model controls for a species, not merely one of them.

### Success Criteria

- **Confirm if**: a dual-global mode improves `R@300` over both single-model controls on a species by a meaningful margin and the result survives artifact review.
- **Reject if**: the dual-global modes tie or lose to the best single-model control, or only improve by a noise-sized amount while adding avoidable complexity.

### Decision Rule

- Promote dual-global retrieval only on species where it clearly beats both single-model controls.
- Prefer `similarity_fuse` unless `concat` wins clearly enough to justify the extra interpretation risk.
- Do not treat a concat tie as evidence that concat is preferable; if the metrics tie, keep the simpler late-fusion interpretation.

## Limitations

- This is still a retrieval-only audit on `full_labeled_train`, not an ARI-backed end-to-end clustering run.
- `concat` is intentionally defined as raw-block concatenation with a single post-concat normalization because block-normalized concat would collapse to the same math as equal-weight similarity fusion and would not be an informative challenger.
