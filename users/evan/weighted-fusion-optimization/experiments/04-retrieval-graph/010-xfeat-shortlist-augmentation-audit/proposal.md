# Proposal: 010-xfeat-shortlist-augmentation-audit

**Status**: `approved`
**Created**: 2026-03-20
**Author**: Codex

## Objective

- Primary metric: same-ID shortlist pair recall at `B = 300`
- Target scope: retrieval-only shortlist augmentation audit
- Decision target: determine whether XFeat can recover true same-ID pairs that the current global shortlist misses under the best current species-specific preprocessing fixtures.

## Hypothesis

XFeat should help most where RET-01 showed weak shortlist recall, especially Salamander and Lynx, because it operates on local correspondences instead of holistic embeddings. The defensible audit is therefore not to pool XFeat descriptors into an image embedding, but to let XFeat score image pairs directly across the full labeled set and then ask whether an XFeat-derived neighbor ranking rescues true same-ID pairs that the current global shortlist misses.

The official docs position XFeat as a local matcher, not an image-level retrieval backbone. This rerun aligns the experiment with that contract: dense XFeat descriptors are extracted once per image, XFeat mutual-match scores are computed for all image pairs, and only then are shortlist metrics measured.

## Compare Against

- Experiment being expanded: [proposal.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/008-global-backbone-shortlist-coverage-audit/proposal.md) and [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/008-global-backbone-shortlist-coverage-audit/results.md)
- Species-specific preprocessing anchor: [working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md)
- Dual-global retrieval follow-up anchor: [proposal.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit/proposal.md)
- External XFeat documentation review: [xfeat-accelerated-features.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/retrieval/xfeat-accelerated-features.md)

## Background

RET-01 showed a real shortlist bottleneck: even at `B=300`, Salamander and Lynx leave many true same-ID pairs unrecovered before local matching ever runs. RET-02 then asked whether combining MegaDescriptor and Miew helps, but XFeat addresses a different failure mode entirely. The official XFeat repo and paper position it as a lightweight local feature extractor and matcher with 64-D descriptors, batched sparse inference, and explicit mutual-NN matching support. That makes it a plausible retrieval-side complement to the current holistic backbones.

The rigorous question is narrower than “does XFeat help matching?” The first question is whether XFeat helps *candidate generation*: does it place missing true pairs inside the shortlist often enough to justify more downstream local-matching cost?

## Method

### Phase-1 Matrix

Run two retrieval modes per species under the current best defensible preprocessing fixture:

1. `global`
2. `global_xfeat_pairwise_rrf`

Pinned fixtures:

- `SalamanderID2025`: `miewid-msv3` on `sam3_masked_rgb_square_pad`
- `LynxID2025`: `miewid-msv3` on `crop_black + hflip`
- `SeaTurtleID2022`: `megadescriptor-l-384` on raw preprocessing

This produces a 6-run phase-1 audit.

### XFeat Implementation Choice

The rerun follows the official pairwise-local API more directly:

- official pieces:
  - `torch.hub.load('verlab/accelerated_features', 'XFeat', ...)`
  - `detectAndComputeDense(...)` for fixed-budget dense descriptors
  - the official mutual-NN matching rule from `match(...)` / `batch_match(...)`
- workspace choices:
  - compute an all-pairs XFeat score matrix from mutual-match counts or ratios instead of building a pooled image embedding
  - derive the XFeat ranking from that full pairwise matrix
  - fuse the global and XFeat rankings with reciprocal-rank fusion

This keeps the experiment aligned with the intended use of XFeat while still answering the shortlist question.

### Setup

| Component | Details |
|-----------|---------|
| Data | labeled `full_labeled_train` subsets, one species per config |
| Compute | 6 single-GPU array tasks, default `%2` concurrency, `32G` memory |
| XFeat input sizing | resize long edge to `1024`, then black-pad to square for batched extraction |
| XFeat extraction | `detectAndComputeDense`, `top_k=4096`, `dense_multiscale=true`, no XFeat TTA by default |
| XFeat pair scoring | all labeled image pairs, mutual-match ratio at `min_cossim=0.82` |
| XFeat shortlist depth | derive `k=300` neighbors from the full XFeat pairwise score matrix so the same `B = 10, 20, 50, 100, 300` metrics remain directly comparable |
| Global combine support | retained from RET-02 so future dual-global + XFeat follow-up does not need new plumbing |
| Local matching | disabled; this remains retrieval-only |

### Procedure

1. Build the current global shortlist control for the species/config.
2. Extract XFeat dense descriptors on the same preprocessed images.
3. Compute XFeat mutual-match scores for all image pairs and derive an XFeat neighbor ranking from that full pairwise matrix.
4. For `global_xfeat_pairwise_rrf`, combine the global and XFeat directed neighbor lists with reciprocal-rank fusion instead of raw score averaging so the experiment does not rely on cross-model score calibration.
4. Record the same directed PR, `mAP`, and shortlist pair recall / precision metrics as RET-01.
5. Record complementarity diagnostics at `B=300`: how many new pairs and new true pairs the fused shortlist adds relative to the global control.

### Variables

- **Independent**: retrieval mode (`global`, `global_xfeat_pairwise_rrf`), species, preprocessing fixture
- **Dependent**: same-ID pair recall / precision at `B`, directed PR, `mAP@10/100/300`, mean query recall, missing-pair counts, new true pairs vs control
- **Controlled**: `k=300`, `b=300`, `mutual_knn=true`, `rerank=none`, `seed=42`, no local matching, same labeled-train evaluation protocol

## Evaluation

### Primary Metric

| Metric | Description |
|--------|-------------|
| same-ID pair recall at `B = 300` | direct measure of whether more true pairs enter the candidate graph |

### Secondary Metrics

| Metric | Description |
|--------|-------------|
| one-way and mutual pair precision at each `B` | measures noise growth alongside recall |
| `mAP@10`, `mAP@100`, `mAP@300` | ranking quality |
| mean query recall | positive recovery per query |
| new true pairs vs global control | whether XFeat contributes genuinely new coverage rather than reordering the same neighbors |
| extraction / fusion runtime | determines whether a later downstream use is practical |

### Success Criteria

- `global_xfeat_pairwise_rrf` improves `R@300` over the matched `global` control on Salamander or Lynx by a non-trivial amount.
- The added pairs at `B=300` contain enough true same-ID pairs that the precision loss is defensible for a downstream local-matching follow-up.

### Decision Rule

- Promote XFeat to a downstream follow-up only if the fused shortlist beats the matched global control on the retrieval metric that matters here: same-ID pair recall.
- Do not promote XFeat into shared knowledge from this rerun unless the all-pairs local score actually improves recall over the embedding-only control.

## Limitations

- This is still shortlist evidence only, not an ARI-backed end-to-end clustering result.
- All-pairs XFeat matching is much more expensive than the old pooled-descriptor heuristic, and this rerun deliberately spends more budget on XFeat detail (`long_edge=1024`, `top_k=4096`) to test whether the earlier low-budget setting understated local-match recall.
- Reciprocal-rank fusion is chosen for robustness, not because the XFeat authors recommend it.
- If compute nodes cannot access GitHub, the launcher will need `XFEAT_REPO_DIR` / `XFEAT_WEIGHTS_PATH` set to a local mirror.
