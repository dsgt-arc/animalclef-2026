## 1. Implementation
- [x] 1.1 Add token pooling configuration (token source/reduce) to CLI commands (`knn`, `fusion`, `tune-mu`).
- [x] 1.2 Extend config/alias lists to include DINOv2 reg4 variants and document supported token pooling values.
- [x] 1.3 Implement a token pooling wrapper that aggregates CLS/patch/register/prefix tokens via configurable reductions.
- [x] 1.4 Wire token pooling options through extractors, pipelines, and tasks (features, similarity, knn, fusion, tune-mu).
- [x] 1.5 Include token pooling settings in timing/results metadata and artifact filenames.
- [x] 1.6 Update CLI examples and validation help text to describe token pooling behavior.

## 2. Validation
- [x] 2.1 Run a smoke k-NN run with `--token-source patch --token-reduce avg` on a small subset.
- [x] 2.2 Run a smoke k-NN run with `--token-source cls --token-reduce first` to confirm default parity.
- [x] 2.3 Verify artifacts differ across token pooling settings and metadata records selection.
