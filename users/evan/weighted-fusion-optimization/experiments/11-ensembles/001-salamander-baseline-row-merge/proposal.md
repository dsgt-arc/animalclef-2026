# Proposal: Salamander Baseline Row Merge

**Status**: approved
**Created**: 2026-03-17
**Author**: Codex

## Objective

- Primary metric: public Kaggle leaderboard score
- Target scope: submission assembly / species-specific routing
- Decision target: measure the leaderboard impact of Salamander-only pipeline changes while holding all non-Salamander predictions fixed to the reviewed `001-baseline-megadescriptor` submission

## Hypothesis

If only the Salamander rows are changed between submissions, public-LB movement is a much cleaner readout of whether a Salamander candidate helps than submitting unrelated full-benchmark changes at the same time.

## Compare Against

- Full baseline submission: `experiments/11-ensembles/001-salamander-baseline-row-merge/configs/001-baseline-megadescriptor-submission.yaml`
- Local A0 reference: `experiments/01-baseline/001-baseline-megadescriptor/`, where Salamander reaches `ari_selected=0.1870`
- Salamander preprocessing lift: `experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation/`, where `sam3_masked_rgb_square_pad` reaches `0.2752`
- Salamander candidate source: `experiments/10-species-specialized/003-salamander-anchor-challengers/`
- Ensemble track home: `experiments/11-ensembles/README.md`

## Background

The local evidence already shows a meaningful Salamander lift over the benchmark baseline. In `001-baseline-megadescriptor`, Salamander reaches only `ari_selected=0.1870`. In `003-salamander-sam3-mask-crop-ablation`, the `sam3_masked_rgb_square_pad` view reaches `0.2752`, a `+0.1209` gain over its matched raw control and `+0.0882` over the A0 baseline. Later reviewed follow-ups improve further: `008-salamander-squarepad-tta-sweep` reaches `0.2821` with `tta-vflip`, and the current `SAL-08` anchor reaches grouped 5-fold mean `ari_selected=0.3141`.

The species-specialized Salamander configs are intentionally `SalamanderID2025` only, so running them directly produces partial submissions with non-Salamander rows backfilled as `cluster_error_0`. That is correct for debugging but not valid for final or scouting Kaggle uploads. The right deployment-time pattern is to generate the Salamander-only file, then splice only its Salamander rows into a frozen full-benchmark submission.

## Method

### Approach

Keep the reviewed full baseline submission fixed. Generate Salamander-only submissions with `single_holdout` configs and merge only the `cluster_SalamanderID2025_*` rows into the full baseline submission.

### Procedure

1. Reuse or regenerate the full `001-baseline-megadescriptor` submission.
2. Run one Salamander-only candidate submission config.
3. Merge only the Salamander rows into the full baseline submission.
4. Submit the merged file to Kaggle.
5. Repeat for the next Salamander candidate while keeping the full baseline file unchanged.

## Limitations

- Public LB remains noisy and can still overstate or understate true private performance.
- This workflow isolates Salamander effects on the leaderboard; it does not replace local CV for internal model ranking.
