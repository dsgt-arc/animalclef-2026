# Results: 010-xfeat-shortlist-augmentation-audit

**Status**: `pending`
**Date Updated**: 2026-03-21
**Author**: Codex
**Decision Impact**: previous `pair_batch_size=2048` RET-03 rerun is retired after deterministic CUDA OOM; a clean rerun is now in progress with `top_k=4096` unchanged and `pair_batch_size=256`, so no new XFeat shortlist conclusion should be drawn until array `28628` finishes and its fresh artifacts are reviewed.

## Summary

The prior high-detail RET-03 rerun failed because the XFeat pairwise scorer attempted a `torch.bmm` allocation of roughly `128 GiB` at `top_k=4096` and `pair_batch_size=2048`. Per the rerun request, the three XFeat configs now keep `top_k=4096` but lower `pair_batch_size` to `256`.

The experiment-local `artifacts/` tree was cleared before relaunch so the next review sees only fresh outputs from the new array job. Until `summary.*` files are written by the new run, RET-01 and RET-02 remain the retrieval-control references for Lynx, Salamander, and SeaTurtle.

## Compare Against

- Competition host baseline: [animalclef-2026-baseline.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/examples/animalclef-2026-baseline.py)
- Workspace retrieval anchors: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/008-global-backbone-shortlist-coverage-audit/results.md) and [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit/results.md)
- RET-03 rerun target configs: [salamander-miew-squarepad-xfeat-pairwise-rrf.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/010-xfeat-shortlist-augmentation-audit/configs/salamander-miew-squarepad-xfeat-pairwise-rrf.yaml), [lynx-miew-cropblack-hflip-xfeat-pairwise-rrf.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/010-xfeat-shortlist-augmentation-audit/configs/lynx-miew-cropblack-hflip-xfeat-pairwise-rrf.yaml), and [seaturtle-mega-raw-xfeat-pairwise-rrf.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/010-xfeat-shortlist-augmentation-audit/configs/seaturtle-mega-raw-xfeat-pairwise-rrf.yaml)

## Reproducibility

| Field | Value |
|------|-------|
| Config path(s) | [configs/](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/010-xfeat-shortlist-augmentation-audit/configs) |
| Output dir | [artifacts/](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/010-xfeat-shortlist-augmentation-audit/artifacts) |
| Launcher | [train.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/010-xfeat-shortlist-augmentation-audit/train.sbatch) |
| Audit script | [run_xfeat_shortlist_audit.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/010-xfeat-shortlist-augmentation-audit/scripts/run_xfeat_shortlist_audit.py) |
| Dataset scope | `SalamanderID2025`, `LynxID2025`, `SeaTurtleID2022` |
| Split strategy / fold | protocol `full_labeled_train` |
| Seed | `42` |
| Active XFeat settings | `top_k=4096`, `pair_batch_size=256`, `pair_block_size=256`, `long_edge=1024`, `pair_score_mode=match_ratio` |
| Job ID(s) | array `28628` launched on 2026-03-21; `28628_0` and `28628_1` started immediately, `28628_[2-5]` are queued behind the `%2` array limit |

## Artifact Validity Checks

- Old artifact state: cleared before relaunch; the current [artifacts/](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/010-xfeat-shortlist-augmentation-audit/artifacts) tree now belongs only to the fresh rerun.
- Partial-dataset caveat: this remains a retrieval-only labeled-train audit, not an ARI-backed end-to-end clustering run.
- Summary integrity: pending until the rerun writes fresh `summary.json`, `summary.md`, `summary_table.csv`, and `_status/final.json`.
- Trust level: pending until the new XFeat branches finish and the fresh artifacts are reviewed.

## Pipeline QA

- Config / output consistency target: only `pair_batch_size` changed from `2048` to `256`; `top_k=4096`, `long_edge=1024`, the species fixtures, and the six-config matrix are otherwise unchanged.
- Validation done before launch: all three edited XFeat YAMLs parse cleanly and the requested `top_k=4096` / `pair_batch_size=256` values are present in the saved configs.
- Review caveat: the previous `2048`-batch failure is still the main implementation warning for this experiment until the new rerun proves the reduced batch size is sufficient.

## Knowledge Update

- Working-knowledge change required now: no
- Why not: the rerun is in progress, so there is no fresh reviewed evidence to promote.

## Artifacts

| Type | Location |
|------|----------|
| Experiment configs | [configs/](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/010-xfeat-shortlist-augmentation-audit/configs) |
| Output root | [artifacts/](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/010-xfeat-shortlist-augmentation-audit/artifacts) |
| Launcher | [train.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/010-xfeat-shortlist-augmentation-audit/train.sbatch) |
| Audit script | [run_xfeat_shortlist_audit.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/010-xfeat-shortlist-augmentation-audit/scripts/run_xfeat_shortlist_audit.py) |

## Next Steps

- Monitor array `28628` to completion and review only the fresh per-config summaries.
- Check the new XFeat branches first for successful `summary.*` emission and any residual CUDA OOM or runtime regressions.
- Compare the completed XFeat runs against the matched global controls before deciding whether this lower-batch workaround deserves any downstream ARI budget.
