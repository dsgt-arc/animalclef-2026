# Results: 006-salamander-aliked-body-score-ablation

## Status

Experiment 6 has been scaffolded but not run yet.

The active design is a four-way ALIKED-only ablation on `SalamanderID2025`:
- `raw-count`
- `raw-ratio`
- `body-count`
- `body-ratio`

The goal is to test whether body masking is being under-rewarded by raw match-count scoring.

## Planned Outputs

- per-run summaries:
  - `artifacts/raw-count/summary.json`
  - `artifacts/raw-ratio/summary.json`
  - `artifacts/body-count/summary.json`
  - `artifacts/body-ratio/summary.json`
- per-run pair benchmarks:
  - `artifacts/<variant>/pair_benchmark/`
- aggregate comparison:
  - `artifacts/comparison_aliked_body_score_variants.json`
  - `artifacts/comparison_aliked_body_score_variants.md`
- per-run baseline anchors:
  - `artifacts/<variant>/comparison_vs_001-baseline-megadescriptor.md`

## Expected Readout

The primary question is whether `body-ratio` improves ALIKED pair discrimination and validation clustering over `body-count` and the raw controls.
