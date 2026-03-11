# Results: 005-salamander-spot-baseline-comparison

## Status

Experiment 5 was re-scoped on March 10, 2026.

The active design is now a three-way local-mask ablation:
- raw local matching
- SAM3 body-masked local matching
- SAM3 spot-masked local matching

Matcher-level pair benchmarks are now part of the required outputs.

Old artifacts from the earlier raw-vs-spot-only design were cleared after the experiment was rewired, so this file is now the tracking note for the updated setup rather than a report of the removed outputs.

## Active Configs

- primary config:
  - `experiments/02-preprocessing/005-salamander-spot-baseline-comparison/config.yaml`
  - body-masked local variant
- controls:
  - `experiments/02-preprocessing/005-salamander-spot-baseline-comparison/configs/raw-local-control.yaml`
  - `experiments/02-preprocessing/005-salamander-spot-baseline-comparison/configs/spot-masked-local.yaml`

## Planned Outputs

- per-run summaries:
  - `artifacts/raw-local-control/summary.json`
  - `artifacts/body-masked-local/summary.json`
  - `artifacts/spot-masked-local/summary.json`
- per-run pair benchmarks:
  - `artifacts/raw-local-control/pair_benchmark/`
  - `artifacts/body-masked-local/pair_benchmark/`
  - `artifacts/spot-masked-local/pair_benchmark/`
- aggregate comparison:
  - `artifacts/comparison_local_mask_variants.json`
  - `artifacts/comparison_local_mask_variants.md`
- visual QA:
  - `artifacts/body_vs_raw_visual_diagnostics/`
  - `artifacts/spot_vs_raw_visual_diagnostics/`
  - `artifacts/body-masked-local/alignment_debug_val/`
  - `artifacts/spot-masked-local/alignment_debug_val/`

## Historical Note

Before this rewrite, the direct raw-vs-spot run showed:
- no gain in selected validation clustering metrics for spot masking
- strong keypoint attrition under spot filtering
- both local-only variants below the A0 baseline

That result is why the current experiment now tests body masking explicitly and includes pair benchmarks as the primary decision tool.
