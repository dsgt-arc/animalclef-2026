# Proposal: 002-seaturtle-multiview-retrieval-sweep

**Status**: ready-to-run
**Created**: 2026-03-16
**Author**: Codex

## Objective

- Primary metric: `ARI`
- Target scope: `SeaTurtleID2022` global retrieval on top of the current reviewed best workspace stack
- Decision target: whether a small pooled multiview should replace the single-view raw MegaDescriptor default for current SeaTurtle ARI-first work

## Hypothesis

SeaTurtle already performs well under the raw MegaDescriptor baseline, so the next useful global change is not a larger blind search. The most plausible cheap gain is to pool one complementary background-suppressed view, `crop_black`, with the current raw full-frame view. If `crop_black` removes nuisance water/background cues without erasing shell and head identity cues, `average` pooling should improve shortlist quality enough to raise downstream `ari_selected`.

## Compare Against

- Competition host baseline: `examples/animalclef-2026-baseline.py`
- Workspace baseline: `experiments/01-baseline/001-baseline-megadescriptor/results.md`
- Previous best-known for target species/stage: `docs/concepts/working-knowledge.md` SeaTurtle row (`001-baseline-megadescriptor-a0`, `ari_selected=0.7389`)
- Working-knowledge entry to confirm or challenge: `docs/concepts/working-knowledge.md` SeaTurtleID2022 row

## Background

Current workspace evidence says SeaTurtle is the strongest current species under the raw MegaDescriptor baseline:

- `001-baseline-megadescriptor-a0` reaches `ari_selected=0.7389` on `SeaTurtleID2022`, which is the current reviewed best-known SeaTurtle setting on disk.
- The same baseline is global-only, so there is still upstream leverage in improving retrieval quality before spending more time on local channels or fusion.

External evidence gives a narrow, species-appropriate multiview prior:

- `docs/references/literature/animalclef-2026/2026-03-16-seaturtleid2022-body-parts.md` argues SeaTurtle identity cues are part-sensitive and that background leakage matters.
- `docs/references/literature/animalclef-2026/2026-03-16-sea-turtle-opposite-profile-similarity.md` argues opposite turtle facial profiles can still share identity signal.

The checked-in segmentation path is closer to SeaTurtle-ready than it was initially:

- the SAM3 preprocessing transform now resolves SeaTurtle-specific prompts and can be exercised through a dataset-agnostic visual QA script
- the default YOLO segmentation weights are still Salamander-specific
- live SAM3 mask QA still depends on a locally available `sam3_model_id` because cluster shells may not have outbound Hugging Face access

That still makes `raw` plus `crop_black` the right first-pass SeaTurtle multiview, because it is already supported, species-agnostic, and tests the background-suppression hypothesis without promoting unreviewed turtle masks into retrieval.

## Method

### Approach

Hold the reviewed SeaTurtle global-only MegaDescriptor stack fixed and change only `preprocessing.multiview_modes` and `preprocessing.multiview_pool`. Include `crop_black` both as a standalone one-view challenger and as the second pooled view so the experiment can distinguish "crop_black alone helps" from "raw plus crop_black helps."

### Setup

| Component | Details |
|-----------|---------|
| Data | `SeaTurtleID2022` only |
| Base config | reviewed raw MegaDescriptor baseline pinned to the SeaTurtle-only species scope |
| Discovery protocol | outer fold `0`, nested tuning enabled |
| CV protocol | grouped 5-fold CV on the control plus the top one or two challengers |
| Compute | one GPU per variant; modest fan-out with `2` concurrent tasks by default |
| Code | `src/animalclef_pipeline/stages/embed_stage.py`, `src/animalclef_pipeline/preprocess/__init__.py`, `src/animalclef_pipeline/dataset_split.py` |

### Procedure

1. Pin the base config to the current reviewed SeaTurtle raw MegaDescriptor baseline shape.
2. Materialize a small discovery matrix that changes only preprocessing views and pooling.
3. Run fold-0 discovery and compare variants on:
   - `ari_selected`
   - pairwise / BCubed F1
   - validation recall@K from stored `val_knn_indices.npy`
   - graph diagnostics and test cluster profile
4. Shortlist the control plus the top one or two challengers.
5. Run 5-fold CV only on the shortlisted variants.
6. Promote a new default only if the ARI gain survives CV review.

### Variables

- **Independent**: `preprocessing.multiview_modes`, `preprocessing.multiview_pool`
- **Dependent**: `ari_selected`, Pairwise F1, BCubed F1, recall@10/20/50, graph purity diagnostics, cluster profile
- **Controlled**: MegaDescriptor backbone, TTA off, retrieval `k/b`, mutual-kNN, no local matching, no calibration, clustering backend and threshold grid

## Discovery Matrix

The matrix is deliberately narrow because only one extra view is currently trustworthy for SeaTurtle in checked-in code.

| Variant | `multiview_modes` | Pool | Why it belongs |
|---------|-------------------|------|----------------|
| `control` | `[]` | `average` | exact raw single-view control |
| `crop-black-only` | `["crop_black"]` | `average` | isolates whether background suppression alone helps or hurts |
| `raw-plus-crop-black-avg` | `["dataset_default", "crop_black"]` | `average` | main multiview hypothesis: raw context plus background suppression |
| `raw-plus-crop-black-max` | `["dataset_default", "crop_black"]` | `max` | checks whether one stronger view should dominate instead of averaging |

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

- **Confirm if**: `raw-plus-crop-black-avg` beats the raw control on fold-0 `ari_selected` without obvious graph-safety regression
- **Promote for CV if**: a challenger improves ARI by `>= 0.01`, or lands within `0.005` while materially improving recall@K or cluster safety
- **Reject if**: `crop_black` loses both as a standalone view and as the pooled second view, or only improves recall while making clustering meaningfully less stable

### Decision Rule

- Keep raw MegaDescriptor as the SeaTurtle default unless a multiview challenger wins reviewed CV.
- Prefer `average` over `max` unless `max` is clearly and stably better, because the working hypothesis is complementary cue fusion rather than winner-take-all dominance.
- Do not expand into segmentation-backed turtle views until visual QA says the masks are sane and this first pass says background-suppressed multiview is worth the budget.

## Limitations

- This experiment changes only global retrieval views, not local matching or clustering logic.
- The strongest literature-backed turtle follow-up would be part-specific views, but those should wait for reviewed SeaTurtle mask QA rather than assuming any new SAM3 prompt profile is already production-ready.
- If a later SeaTurtle local stack becomes the reviewed best-known default, this experiment should be re-pinned before promotion into working knowledge.
