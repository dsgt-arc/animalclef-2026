# Change: Add retrieval-stage k-reciprocal reranking

## Why
Experiment `04-retrieval-graph/003-k-reciprocal-jaccard-rerank` already defines a desired `retrieval.rerank` config contract, but the pipeline still builds shortlist graphs directly from the raw calibrated global similarity matrix. That blocks rerank experiments and forces any comparison in `004-retrieval-graph-to-clustering-handoff-check` to stay on the raw graph path.

## What Changes
- Add a reusable `retrieval.rerank` config block with `method`, `k1`, `k2`, and `lambda_value`
- Apply k-reciprocal/Jaccard reranking after global similarity is computed and before KNN graph construction
- Record rerank metadata in diagnostics and pair-benchmark outputs
- Extend experiment `004` to compare raw vs reranked graph handoff across clustering backends

## Impact
- Affected specs: `animalclef-retrieval`
- Affected code:
  - `users/evan/weighted-fusion-optimization/src/animalclef_pipeline/config.py`
  - `users/evan/weighted-fusion-optimization/src/animalclef_pipeline/shortlist/`
  - `users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/004-retrieval-graph-to-clustering-handoff-check/`
