# Proposal: 008-global-backbone-shortlist-coverage-audit

**Status**: ready-to-run (phase-2 preprocessing expansion)
**Created**: 2026-03-20
**Author**: Codex

## Objective

- Primary metric: same-ID shortlist pair recall at `B = {10, 20, 50, 100, 300}`
- Target scope: shortlist-coverage diagnostics for `SalamanderID2025`, `LynxID2025`, and `SeaTurtleID2022`
- Phase-2 decision target: test whether the best-reviewed Salamander preprocessing and the requested Lynx `crop_black` flip variants materially improve retrieval coverage before spending more budget downstream

## Hypothesis

If shortlist misses are still driven by weak global ranking, stronger species-specific preprocessing should raise one-way recall before mutual pruning is even applied. In particular:

- Salamander `sam3_masked_rgb_square_pad + tta_vflip` should improve same-ID recovery relative to the phase-1 raw preprocessing audit.
- Lynx `crop_black` flip variants may change retrieval quality enough to justify a different audit control for later local or fusion work.

## Compare Against

- Competition host baseline: [animalclef-2026-baseline.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/examples/animalclef-2026-baseline.py), which uses MegaDescriptor for Salamander and SeaTurtle and MiewID for Lynx
- Phase-1 audit review in this folder: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/008-global-backbone-shortlist-coverage-audit/results.md)
- Salamander preprocessing anchor: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation/results.md) and [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/008-salamander-squarepad-tta-sweep/results.md)
- Lynx preprocessing anchor: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/002-lynx-crop-black-ablation/results.md)
- Working-knowledge entries: [working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md)

## Background

The phase-1 two-config audit already separated ranking failure from mutual-pruning failure for the plain backbone controls. The remaining open question is whether that diagnosis changes when the backbone sees the best-reviewed species-specific preprocessing rather than the earlier raw/default view stack.

This experiment keeps the task retrieval-only and extends it in a way that matches the current config limitations. Global TTA flags are config-wide rather than dataset-specific, so the preprocessing expansion is split into Salamander-only and Lynx-only configs instead of forcing a single mixed-species config with incorrect shared TTA settings.

## Method

### Phase Structure

Phase 1 is already completed and reviewed in [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/008-global-backbone-shortlist-coverage-audit/results.md):

- cross-species `MegaDescriptor-L-384` baseline audit
- cross-species `MiewID-MSV3` baseline audit

Phase 2 adds the new preprocessing probes requested here:

- Salamander-only:
  - `megadescriptor-salamander-sam3-squarepad-vflip`
  - `miew-salamander-sam3-squarepad-vflip`
- Lynx-only:
  - `megadescriptor-lynx-crop-black`
  - `megadescriptor-lynx-crop-black-vflip`
  - `megadescriptor-lynx-crop-black-hflip`
  - `megadescriptor-lynx-crop-black-hflip-vflip`
  - `miew-lynx-crop-black`
  - `miew-lynx-crop-black-vflip`
  - `miew-lynx-crop-black-hflip`
  - `miew-lynx-crop-black-hflip-vflip`

SeaTurtle keeps the phase-1 baseline outputs as the current reference because no new SeaTurtle preprocessing change was requested.

### Setup

| Component | Details |
|-----------|---------|
| Data | labeled train rows only by default; optional `pipeline_val` mode remains available for exact comparability to clustering fold-0 |
| Compute | 1 GPU per config; phase-2 launcher is a 10-task array capped at `%4` concurrent tasks |
| Salamander preprocessing | `sam3_masked_rgb_square_pad` with `tta_vflip=true` |
| Lynx preprocessing | `crop_black` with no TTA, `vflip`, `hflip`, and `hflip+vflip` variants |
| SeaTurtle preprocessing | unchanged from phase 1 |
| Local matching | disabled; this remains retrieval-only by design |
| Code | experiment-local script reusing `src/animalclef_pipeline` dataset loading, embedding, and shortlist helpers |

### Procedure

1. Load labeled train rows for the requested dataset subset.
2. Build global similarities with one backbone/config at a time.
3. Apply retrieval rerank if the config asks for it.
4. Build the top-`300` neighbor list once.
5. Derive the requested `B` values from that same neighbor list.
6. Report directed retrieval quality plus one-way and mutual shortlist coverage.

### Variables

- **Independent**: global backbone, species-specific preprocessing mode, global TTA setting, shortlist budget `B`
- **Dependent**: same-ID shortlist recall, shortlist precision, directed PR curve, `mAP@10/100/300`, mean query recall, missing-pair counts
- **Controlled**: same dataset rows, same top-`300` audit depth, same evaluation code path, no local matching, no fusion, no clustering

## Evaluation

### Primary Metric

| Metric | Description |
|--------|-------------|
| same-ID pair recall at `B` | fraction of true unordered same-ID pairs that appear in the shortlist |

### Secondary Metrics

| Metric | Description |
|--------|-------------|
| pair precision at `B` | shortlist purity; helps show the recall / noise tradeoff |
| directed PR curve | query-neighborhood precision / recall through top-`300` |
| `mAP@10`, `mAP@100`, `mAP@300` | ranking quality for queries with at least one mate in the evaluation set |
| mean query recall@`10/100/300` | how much of each query's positive set is recovered |
| missing true-pair CSVs | concrete identities that still fail to appear by `B = 300` |

## Success Criteria

- Salamander `sam3_masked_rgb_square_pad + tta_vflip` improves one-way and mutual pair recall over the phase-1 raw preprocessing baseline for the same backbone.
- At least one Lynx `crop_black` flip variant improves on the Lynx-only `crop_black` no-TTA control strongly enough to justify a downstream follow-up.
- The expansion clarifies whether the remaining bottleneck is still backbone ranking, or whether preprocessing already recovers enough pairs that shortlist policy becomes the next limiter.

## Decision Rule

- This remains a retrieval-diagnostic experiment, not an ARI promotion step.
- Use one-way versus mutual pair recall to decide whether the loss is in ranking or pruning.
- If preprocessing raises one-way recall substantially, it is a candidate for downstream validation.
- Do not promote the result into working knowledge until a reviewed downstream ARI run confirms the shortlist improvement matters end-to-end.

## Limitations

- This does not answer ARI directly; it isolates shortlist coverage.
- Species-specific configs are required because the shared global TTA flags are config-wide, not dataset-specific.
- SeaTurtle is intentionally unchanged in phase 2.
