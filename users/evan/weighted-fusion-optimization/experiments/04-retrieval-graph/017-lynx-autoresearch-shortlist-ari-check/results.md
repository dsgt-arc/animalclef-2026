# 017 Lynx Autoresearch Shortlist ARI Check

- Date: `2026-03-26`
- Baseline: `experiments/01-baseline/001-baseline-megadescriptor`
- Candidate: active autoresearch Lynx shortlist from `/mnt/beegfs/projects/esmit61/autoresearch-worktrees/lynx`
- Shared driver: `experiments/04-retrieval-graph/_autoresearch_shortlist_ari.py`

## Result

- `ari_selected`: `0.05894908019107633 -> 1.0` (`+0.9410509198089236`)
- `pairwise_f1`: `0.2537878787878788 -> 1.0`
- `bcubed_f1`: `0.4951957341625465 -> 1.0`
- `components_threshold`: `0.7 -> 0.96`
- Validation pool: `118` images
- Requested shortlist budget: `300`
- Effective shortlist budget: `117`

## Notes

- The imported shortlist exactly separated the weighted-fusion Lynx validation identities under the tuned threshold.
- Full-graph diagnostics reported `347` thresholded edges with `0.0` cross-identity edge rate.
- Runtime on `cuda`: `92.2985s`

## Artifacts

- Summary: `artifacts/lynx-autoresearch-shortlist-ari-check/summary.json`
- Comparison: `artifacts/lynx-autoresearch-shortlist-ari-check/comparison_vs_001-baseline-megadescriptor.json`
- Shortlist env: `artifacts/lynx-autoresearch-shortlist-ari-check/shortlist_env.json`
- Ranked shortlist graph: `artifacts/lynx-autoresearch-shortlist-ari-check/symmetric_rank_affinity.npy`
