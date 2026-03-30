# 018 Sea Turtle Autoresearch Shortlist ARI Check

- Date: `2026-03-26`
- Baseline: `experiments/01-baseline/001-baseline-megadescriptor`
- Candidate: active autoresearch Sea Turtle shortlist from `/mnt/beegfs/projects/esmit61/autoresearch-worktrees/sea_turtle`
- Shared driver: `experiments/04-retrieval-graph/_autoresearch_shortlist_ari.py`

## Result

- `ari_selected`: `0.7388747525617033 -> 0.5282879438597179` (`-0.21058680870198543`)
- `pairwise_f1`: `0.7446988973706531 -> 0.5486988847583643`
- `bcubed_f1`: `0.7824224126448521 -> 0.799227118355483`
- `components_threshold`: `0.75 -> 0.96`
- Validation pool: `629` images
- Requested shortlist budget: `300`
- Effective shortlist budget: `300`

## Notes

- The shortlist branch is excellent for pair-recall at `b300`, but the induced clustering graph is too dense/noisy for downstream ARI on the weighted-fusion validation split.
- Full-graph diagnostics reported `2694` thresholded edges with `0.2457312546399406` cross-identity edge rate.
- Runtime on `cuda`: `107.1405s`

## Artifacts

- Summary: `artifacts/sea-turtle-autoresearch-shortlist-ari-check/summary.json`
- Comparison: `artifacts/sea-turtle-autoresearch-shortlist-ari-check/comparison_vs_001-baseline-megadescriptor.json`
- Shortlist env: `artifacts/sea-turtle-autoresearch-shortlist-ari-check/shortlist_env.json`
- Ranked shortlist graph: `artifacts/sea-turtle-autoresearch-shortlist-ari-check/symmetric_rank_affinity.npy`
