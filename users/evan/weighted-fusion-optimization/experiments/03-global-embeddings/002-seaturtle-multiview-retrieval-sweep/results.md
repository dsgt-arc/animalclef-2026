# Results: 002-seaturtle-multiview-retrieval-sweep

**Status**: `pending`
**Date Completed**: 2026-03-16
**Author**: Codex
**Decision Impact**: pending

## Summary

This experiment folder is materialized but not run yet. It is the first concrete SeaTurtle multiview retrieval test in the current package pipeline, pinned to the reviewed raw MegaDescriptor baseline and focused on one code-safe complementary view: `crop_black`.

The main decision question is narrow: does `raw + crop_black` improve SeaTurtle `ari_selected` enough to justify replacing the raw single-view control? Segmentation-backed turtle multiviews are still intentionally deferred, but the constraint has shifted: SeaTurtle-specific SAM3 prompts and visual QA now exist in checked-in code, while YOLO weights remain Salamander-specific and live mask QA still needs a local or cached `sam3_model_id`.

## Compare Against

- Competition host baseline: `examples/animalclef-2026-baseline.py`
- Workspace baseline: `experiments/01-baseline/001-baseline-megadescriptor/results.md` with SeaTurtle `ari_selected=0.7389`
- Previous best-known for target species/stage: `docs/concepts/working-knowledge.md` SeaTurtleID2022 row with `001-baseline-megadescriptor-a0`, `ari_selected=0.7389`

## Key Metrics

### Primary Metric

| Scope | ARI | Delta vs main compare target | Notes |
|------|-----|-------------------------------|-------|
| `SeaTurtleID2022` | `n/a` | `n/a` | discovery not run yet |

### Secondary Metrics

| Scope | Pairwise F1 | BCubed F1 | Other | Notes |
|------|-------------|-----------|-------|-------|
| `SeaTurtleID2022` | `n/a` | `n/a` | `recall@10/20/50`, cluster profile pending | discovery not run yet |

## Reproducibility

| Field | Value |
|------|-------|
| Config path | `experiments/03-global-embeddings/002-seaturtle-multiview-retrieval-sweep/config.yaml` |
| Output dir | `experiments/03-global-embeddings/002-seaturtle-multiview-retrieval-sweep/artifacts/` |
| Registry path | `experiments/03-global-embeddings/002-seaturtle-multiview-retrieval-sweep/artifacts/discovery/experiment_registry.jsonl` |
| Job ID(s) | not submitted yet |
| Dataset scope | `SeaTurtleID2022` |
| Split strategy / fold | fold-0 discovery, then grouped 5-fold CV for shortlisted variants |
| Seed | `42` |
| Runtime | pending |

## Artifact Validity Checks

- Log health: not applicable yet; no run logs exist
- Partial-dataset caveat: expected and intentional because this is a species-only experiment
- Submission / summary integrity: pending first run
- Reused outputs or stale artifacts: none yet
- Status contract integrity: pending first run
- Trust level: not decision-ready until discovery artifacts exist

## Pipeline QA

- Config/registry consistency: the pinned base config matches the reviewed SeaTurtle raw MegaDescriptor baseline shape, narrowed to `SeaTurtleID2022`
- Evaluation protocol issues: none identified at materialization time
- Implementation concerns: segmentation-backed turtle multiviews are intentionally excluded for this first pass because SeaTurtle SAM3 prompts are new and not yet reviewed visually, and the default YOLO weights are still Salamander-specific
- Error summary: none at materialization time

## Analysis

This is a deliberately narrow experiment. SeaTurtle is already the strongest current species under the reviewed raw MegaDescriptor baseline, so the right first multiview is not a large search. The only trustworthy extra view already implemented for this species is `crop_black`, and it addresses a plausible nuisance factor, background leakage, without introducing species-mismatched segmentation logic.

Including `crop-black-only` as a one-view challenger matters because it prevents a false conclusion. If `raw-plus-crop-black-avg` wins, the follow-up depends on whether the gain came from multiview complementarity or from `crop_black` simply being the better single view. This folder is designed to answer that cleanly.

## Knowledge Update

- Working-knowledge change required: no
- If no: this experiment is not run yet, so there is no artifact-backed SeaTurtle result to promote

## Artifacts

| Type | Location |
|------|----------|
| Base config | `experiments/03-global-embeddings/002-seaturtle-multiview-retrieval-sweep/config.yaml` |
| Proposal | `experiments/03-global-embeddings/002-seaturtle-multiview-retrieval-sweep/proposal.md` |
| Discovery launcher | `experiments/03-global-embeddings/002-seaturtle-multiview-retrieval-sweep/train.sbatch` |
| Discovery materializer | `experiments/03-global-embeddings/002-seaturtle-multiview-retrieval-sweep/scripts/materialize_multiview_configs.py` |
| Discovery comparer | `experiments/03-global-embeddings/002-seaturtle-multiview-retrieval-sweep/scripts/compare_multiview_variants.py` |
| CV launcher | `experiments/03-global-embeddings/002-seaturtle-multiview-retrieval-sweep/confirm_cv.sbatch` |
| CV comparer | `experiments/03-global-embeddings/002-seaturtle-multiview-retrieval-sweep/scripts/compare_cv_variants.py` |

## Next Steps

- run fold-0 discovery on `control`, `crop-black-only`, `raw-plus-crop-black-avg`, and `raw-plus-crop-black-max`
- review recall@K, cluster profile, and graph diagnostics alongside `ari_selected`
- submit grouped 5-fold CV only for the control plus the strongest one or two challengers
