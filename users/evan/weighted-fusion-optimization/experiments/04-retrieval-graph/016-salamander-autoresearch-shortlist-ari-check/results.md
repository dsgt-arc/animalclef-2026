# Results: 016-salamander-autoresearch-shortlist-ari-check

**Status**: `completed`
**Date Completed**: 2026-03-26 (job `28866`, completed on `node81.cluster`)
**Author**: Codex

## Summary

Compare the weighted-fusion Salamander baseline in [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/001-baseline-megadescriptor/results.md) against the active autoresearch Salamander shortlist from [strategy.py](/mnt/beegfs/projects/esmit61/autoresearch-worktrees/salamander/shortlist/strategy.py), using the same weighted-fusion validation split and nested ARI protocol.

Main outcome:
- `ari_selected` improved from `0.18697371042669436` to `0.19955554379745497` (`+0.012581833370760603`) on the exact same Salamander nested eval split (`fit=145`, `eval=62`).
- `pairwise_f1` improved from `0.19607843137254902` to `0.2558139534883721`.
- `bcubed_f1` dropped from `0.5607836690650514` to `0.517201942195265`.
- The tuned connected-components threshold moved from the baseline `0.90` to `0.96`.

## Interpretation

The active autoresearch shortlist helps downstream ARI under this simple clustering conversion, but the gain is modest and comes with a more merged clustering profile: `14` predicted clusters with `35.7%` singleton rate on the nested eval subset, versus the baseline’s `52` predicted clusters and `84.6%` singleton rate.

One important constraint from this run: although the active Salamander branch supports adaptive `161/224` rescue sizing, the weighted-fusion `207`-image validation pool never triggered the high-rescue path. Every query used the low rescue size of `161`, so this result is measuring the current shortlist logic under the smaller validation-pool regime, not the full `224`-tail behavior seen in larger autoresearch evaluations.

## Artifacts

- Candidate run directory: [salamander-autoresearch-shortlist-ari-check-r1](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/016-salamander-autoresearch-shortlist-ari-check/artifacts/salamander-autoresearch-shortlist-ari-check-r1)
- Summary: [summary.json](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/016-salamander-autoresearch-shortlist-ari-check/artifacts/salamander-autoresearch-shortlist-ari-check-r1/summary.json)
- Metric comparison: [comparison_vs_001-baseline-megadescriptor.json](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/016-salamander-autoresearch-shortlist-ari-check/artifacts/salamander-autoresearch-shortlist-ari-check-r1/comparison_vs_001-baseline-megadescriptor.json)
- Human-readable comparison: [comparison_vs_001-baseline-megadescriptor.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/016-salamander-autoresearch-shortlist-ari-check/artifacts/salamander-autoresearch-shortlist-ari-check-r1/comparison_vs_001-baseline-megadescriptor.md)
- Merge diagnostics: [merge_stats.json](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/016-salamander-autoresearch-shortlist-ari-check/artifacts/salamander-autoresearch-shortlist-ari-check-r1/merge_stats.json)
- Full-val clusters: [val_clusters_full.csv](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/016-salamander-autoresearch-shortlist-ari-check/artifacts/salamander-autoresearch-shortlist-ari-check-r1/val_clusters_full.csv)
- Eval-only clusters: [val_clusters_eval.csv](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/016-salamander-autoresearch-shortlist-ari-check/artifacts/salamander-autoresearch-shortlist-ari-check-r1/val_clusters_eval.csv)

## Notes

The first attempt (`28865`) failed in the weighted-fusion environment because the cached Miew remote-code model expected an older `transformers` interface (`MiewIdNet` missing `all_tied_weights_keys`). The successful rerun used a local compatibility shim in [run_autoresearch_shortlist_ari_check.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/016-salamander-autoresearch-shortlist-ari-check/scripts/run_autoresearch_shortlist_ari_check.py) and switched the launcher to the project venv’s direct Python entrypoint in [train.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/016-salamander-autoresearch-shortlist-ari-check/train.sbatch).
