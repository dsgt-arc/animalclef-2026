# Proposal: 001-salamander-multiview-retrieval-sweep

**Status**: ready-to-run
**Created**: 2026-03-15
**Author**: Codex

## Objective

- Primary metric: `ARI`
- Target scope: `SalamanderID2025` global retrieval on top of the current reviewed best full stack
- Decision target: whether pooled global multi-view similarity should replace the single-view `sam3_masked_rgb_square_pad` default for current Salamander ARI-first work

## Hypothesis

The current Salamander winner uses one global preprocessing view: `sam3_masked_rgb_square_pad`. That view is strong, but it may still miss same-ID neighbors when the crop is too tight or when the masked crop removes useful contextual cues. Pooling a small number of carefully chosen global views should improve shortlist recall enough to raise downstream `ari_selected` without changing the local ALIKED stack.

## Compare Against

- Competition host baseline: `examples/animalclef-2026-baseline.py`
- Workspace baseline: `experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation/results.md`
- Previous best-known for target species/stage: `experiments/02-preprocessing/008-salamander-squarepad-tta-sweep/results.md`
- Working-knowledge entry to confirm or challenge: `docs/concepts/working-knowledge.md` Salamander preprocessing and TTA entries

## Background

Current workspace evidence already gives a strong prior for which Salamander views are worth mixing:

- `003-salamander-sam3-mask-crop-ablation` established `sam3_masked_rgb_square_pad` as the strongest single view, with `sam3_masked_rgb_square_pad_fullframe` second and direct `sam3_masked_rgb` well behind.
- The current reviewed Salamander best `008` adds `tta-vflip` plus raw ALIKED local matching on top of that same square-pad base.
- The strongest public AnimalCLEF 2025 methods still follow a shortlist-first structure, so improving global retrieval remains upstream leverage rather than a cosmetic tweak.

External retrieval literature is also directionally relevant:

- k-reciprocal and retrieval-side refinement methods help only when the candidate set already contains the right neighbors.
- test-time augmentation for content-based retrieval can improve ranking quality, but gains depend on which views are pooled and whether average or max pooling is used.

This makes a small, controlled global multiview sweep the right next test before moving deeper into fusion or clustering.

## Method

### Approach

Hold the current reviewed Salamander stack fixed and change only `preprocessing.multiview_modes` and `preprocessing.multiview_pool`. Discovery focuses on view sets that are already plausible from local workspace evidence rather than broad random combinations.

### Setup

| Component | Details |
|-----------|---------|
| Data | `SalamanderID2025` only |
| Base config | current reviewed best from `008` `tta-vflip` |
| Discovery protocol | outer fold `0`, nested tuning enabled |
| CV protocol | grouped 5-fold CV on top two challengers plus the control |
| Compute | one GPU per variant; modest fan-out with `2-4` concurrent tasks |
| Code | `src/animalclef_pipeline/stages/embed_stage.py`, `src/animalclef_pipeline/preprocess/__init__.py`, `src/animalclef_pipeline/stages/shortlist_stage.py` |

### Procedure

1. Pin the base config to the current reviewed Salamander winner from `008` `tta-vflip`.
2. Materialize the discovery matrix by changing only multiview modes and pooling.
3. Run fold-0 discovery and compare variants on:
   - `ari_selected`
   - pairwise / BCubed F1
   - validation recall@K from stored `val_knn_indices.npy`
   - graph diagnostics and test cluster profile
4. Shortlist the control plus the top one or two challengers.
5. Run 5-fold CV only on those shortlisted variants.
6. Promote a new default only if the gain survives CV review.

### Variables

- **Independent**: `preprocessing.multiview_modes`, `preprocessing.multiview_pool`
- **Dependent**: `ari_selected`, Pairwise F1, BCubed F1, recall@10/20/50, graph purity diagnostics, cluster profile
- **Controlled**: `tta-vflip`, ALIKED local channel, score mode, fusion, clustering backend, threshold grid

## Discovery Matrix

The matrix is intentionally biased toward views with prior support in `003`.

| Variant | `multiview_modes` | Pool | Why it belongs |
|---------|-------------------|------|----------------|
| `control` | `[]` | `average` | current reviewed best single-view control |
| `default-plus-raw-avg` | `["dataset_default", "none"]` | `average` | tests whether raw context complements the cropped masked view |
| `default-plus-raw-max` | `["dataset_default", "none"]` | `max` | tests whether one stronger view should dominate |
| `default-plus-masked-avg` | `["dataset_default", "sam3_masked_rgb"]` | `average` | tests whether direct masked resize adds complementary retrieval evidence |
| `default-plus-masked-max` | `["dataset_default", "sam3_masked_rgb"]` | `max` | same view pair with more aggressive pooling |
| `default-plus-fullframe-avg` | `["dataset_default", "sam3_masked_rgb_square_pad_fullframe"]` | `average` | strongest single-view challenger from `003` |
| `default-plus-fullframe-max` | `["dataset_default", "sam3_masked_rgb_square_pad_fullframe"]` | `max` | checks whether fullframe should dominate when it is useful |
| `default-plus-raw-plus-fullframe-avg` | `["dataset_default", "none", "sam3_masked_rgb_square_pad_fullframe"]` | `average` | one restrained three-view challenger mixing crop, context, and full-frame mask |

## Evaluation

### Primary Metric

| Metric | Description |
|--------|-------------|
| `ari_selected` | competition objective and default decision metric |

### Secondary Metrics

| Metric | Description |
|--------|-------------|
| `pairwise_f1` | pair-level cluster quality |
| `bcubed_f1` | assignment quality with singleton sensitivity |
| `recall@10/20/50` | whether multiview helps put true mates into the shortlist |
| `graph_diagnostics` | bridge-risk and cross-identity edge-rate shifts |
| `largest_cluster_share_test` | test-time merge-risk diagnostic |

### Success Criteria

- **Confirm if**: at least one multiview variant beats the control on fold-0 `ari_selected`, and the win is not accompanied by obviously worse graph or cluster safety
- **Promote for CV if**: a challenger improves ARI by `>= 0.01`, or lands within `0.005` while materially improving recall@K or test cluster safety
- **Reject if**: all challengers lose to the control on ARI, or only help recall while making clustering meaningfully less stable

### Decision Rule

- Keep `sam3_masked_rgb_square_pad` single-view as the default unless a multiview challenger wins reviewed CV.
- If average and max both help for the same view pair, prefer the more stable CV result rather than the larger fold-0 gain.
- If no challenger wins clearly, do not expand the multiview search space further before other upstream branches settle.

## Limitations

- This experiment changes only global retrieval views, not the local matcher operating point.
- The three-view challenger is intentionally limited to one combination to avoid a combinatorial expansion before there is evidence multiview helps.
- If `009`, `SAL-08`, or `SAL-11` later produce a new reviewed Salamander winner, this experiment should be re-pinned before promotion into working knowledge.
