## 1. Retrieval config and shortlist pipeline
- [x] 1.1 Add `retrieval.rerank` config fields and validation
- [x] 1.2 Implement k-reciprocal/Jaccard reranking in the shortlist utilities
- [x] 1.3 Apply the same rerank-aware shortlist path in calibration, validation, prediction, and pair benchmark

## 2. Diagnostics and experiment wiring
- [x] 2.1 Record rerank metadata in dataset diagnostics and benchmark summaries
- [x] 2.2 Add reranked `004` experiment configs and update its SLURM launcher
- [x] 2.3 Update `004` proposal/results docs to describe the paired raw-vs-rerank comparison

## 3. Validation
- [x] 3.1 Add focused tests for config loading and rerank invariants
- [x] 3.2 Validate the OpenSpec change with `openspec validate --strict`
