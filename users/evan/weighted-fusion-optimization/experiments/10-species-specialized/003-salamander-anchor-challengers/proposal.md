# Proposal: Salamander Anchor Challengers

**Status**: approved
**Created**: 2026-03-17
**Author**: Codex

## Objective

- Primary metric: `ARI`
- Target scope: species-specific
- Decision target: confirm whether the reviewed `SAL-08` anchor should remain the Salamander default and whether the `rawavg` challenger justifies promotion into `experiments/11-ensembles/` or Kaggle scouting

## Hypothesis

The current best-reviewed Salamander stack is `SAL-08` `le448-kp1536`. The only challenger still worth carrying in this species-specialized pack is the historical raw-plus-masked multiview average (`rawavg`). Other Salamander-specific branches are already negative, too weak, or intentionally excluded from this follow-up set.

## Compare Against

- Competition host baseline: `examples/animalclef-2026-baseline.py`
- Workspace baseline: `experiments/02-preprocessing/008-salamander-squarepad-tta-sweep/`
- A0 global-only benchmark baseline: `experiments/01-baseline/001-baseline-megadescriptor/`, where Salamander reaches `ari_selected=0.1870`
- Previous best-known for target species/stage: `experiments/05-local-matching/001-salamander-aliked-operating-point/`
- Working-knowledge entry to confirm or challenge: `docs/concepts/working-knowledge.md`

## Background

The local evidence already shows why Salamander-specific preprocessing is worth carrying into Kaggle probes. The A0 global-only baseline `001-baseline-megadescriptor` reaches only `ari_selected=0.1870` on Salamander. The preprocessing ablation in `003-salamander-sam3-mask-crop-ablation` then shows `sam3_masked_rgb_square_pad` at `0.2752`, which is `+0.1209` over its matched raw control and `+0.0882` over the A0 baseline. The later raw-base TTA follow-up `008-salamander-squarepad-tta-sweep` pushes that reviewed line to `0.2821`, and the current best trustworthy staged-package stack `SAL-08` `le448-kp1536` reaches grouped 5-fold mean `ari_selected=0.3141`.

This follow-up pack now keeps only one challenger on top of that base: averaging masked plus raw global views.

## Method

### Approach

Materialize two Salamander-only configs inside the species-specialized track for grouped CV, plus submission-time `single_holdout` versions for Kaggle row-substitution into a full multi-species submission.

### Setup

| Component | Details |
|-----------|---------|
| Data | `SalamanderID2025`, grouped identity CV, nested tuning enabled |
| Compute | single-GPU grouped CV runs |
| Dependencies | staged package in `src/animalclef_pipeline/`, MegaDescriptor, SAM3, wildlife-tools ALIKED |
| Code | `src/animalclef_pipeline/`, `experiments/05-local-matching/001-salamander-aliked-operating-point/` |

### Procedure

1. Use `configs/salamander-anchor-le448-kp1536.yaml` as the control.
2. Run grouped CV for `rawavg` against the same Salamander split protocol.
3. Promote the challenger only if it survives grouped CV or produces a clean fixed-submission public-LB gain.

### Variables

- **Independent**: global multiview (`off` vs `rawavg`)
- **Dependent**: `ari_selected`
- **Controlled**: retrieval regime, preprocessing mode, base global model, local matcher, fusion, calibration, clustering, Salamander-only dataset scope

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

Main comparison target is `SAL-08` `le448-kp1536` at grouped 5-fold mean `ari_selected=0.3141`.

### Success Criteria

- **Confirm if**: the challenger beats the anchor on grouped CV by a meaningful ARI margin or clearly helps public LB after Salamander-row substitution into a fixed full submission
- **Reject if**: the challenger ties or trails the anchor without a compelling operational or leaderboard reason

### Decision Rule

- Keep `SAL-08` as the Salamander default unless grouped CV or a tightly controlled Kaggle scout says otherwise.
- Only carry forward the challenger if it survives grouped CV or produces a credible LB gain without confounding changes elsewhere.
- Update `docs/concepts/working-knowledge.md` only after a completed, reviewed run changes the best-known recommendation.

## Limitations

- These configs are Salamander-only and are not full benchmark submission YAMLs.
- Kaggle signals are only interpretable if non-Salamander rows are held fixed while swapping Salamander predictions.
