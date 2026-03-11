# AnimalCLEF 2026 Pipeline — Rigorous Architectural Review & Implementation Plan

**Date**: 2026-02-27  
**Last Updated**: 2026-02-28 (implementation tracking refresh)  
**Scope**: Full codebase audit, bug report, gap analysis against experiment plan, and step-by-step remediation

---

## Part 1: Bugs and Correctness Issues

Status: **DONE** (8/8 tracked Phase 0 items complete).

Resolved in code:
- Validation cap logic uses configured `val_max_total` (no bypass).
- Connectivity import path is canonical from `graph`.
- Kornia extraction now aborts on high failure rate (>20%).
- Seed setup enforces deterministic cuDNN behavior.
- Clustering default threshold grids are aligned with template values.
- Unknown config keys now emit warnings instead of silently disappearing.
- `normalize_similarity_output` now supports multi-threshold channel outputs.
- `bcubed_f1` now warns on large `n` (`n > 5000`) for metric-cost visibility.
- `build_failure_case_bundle` now warns on large `n` (`n > 5000`) and uses a more scalable grouped transform path.

Remaining:
- None in Part 1.

## Part 2: Missing Evaluation / Baseline Capabilities

Status: **DONE** (tracked Part 2 items implemented).

Resolved in code:
- `recall_at_k(knn_indices, labels, k)` in `eval/metrics.py`.
- Pair benchmark infrastructure with persistent IO, ROC-AUC/PR-AUC, score summaries, and timing-per-pair fields.
- Calibration evaluation metrics (`ECE`, `Brier`, calibration-curve data).
- Connected-components clustering backend and tuning support.
- Species-separation guard (`species` uniqueness assertion per run).

---

## Part 3: Structural / Modularity Issues

Status: **DONE** (tracked Part 3 items implemented).

Resolved in code:
- Introduced staged pipeline modules under `src/animalclef_pipeline/stages/` and rewired `main.py` into a stage orchestrator.
- Added explicit fit/predict separation for fusion and clustering via stage model objects.
- Replaced duplicated local `_log` functions with shared logger utilities in `src/animalclef_pipeline/logging.py`.
- Moved calibration orchestration API to `calibrate_pipeline.py` and left `calibration.py` as a compatibility shim.
- Added lightweight experiment management in `src/animalclef_pipeline/experiment_log.py` and automatic run registry appends from `main.py`.

---

## Part 4: Config Architecture Issues

### 4.1 — Missing config fields for experiment plan features

Status: **PARTIAL**.

Implemented:
- `GatingConfig` and `LocalConfig.gating` were added.

Remaining (optional but still listed in original plan):
- Add explicit pipeline stage flags in config (for example `skip_local_matching`, `skip_calibration`, `embedding_only`) instead of relying only on runner behavior.

Original target shape:

```python
@dataclass
class PipelineStagesConfig:
    skip_local_matching: bool = False
    skip_calibration: bool = False
    embedding_only: bool = False  # shortcut: skip local + simplified clustering

@dataclass
class GatingConfig:
    enabled: bool = False
    low_threshold: float = 0.15
    high_threshold: float = 0.85

@dataclass
class LocalConfig:
    # ... existing fields ...
    gating: GatingConfig = field(default_factory=GatingConfig)
```

### 4.2 — No config validation

Status: **DONE**.

Implemented:
- `PipelineConfig.validate()` in `config.py`.
- Validation call after `load_config()`.
- Validation call at start of `run_pipeline()`.
- Dependency/method checks including `b <= k`, clustering/fusion method validity, and optional dependency guards.

---

## Part 5: Step-by-Step Implementation Plan

### Phase 0 — Fix Bugs (do this first, everything depends on correct metrics)

Status: **DONE** (8/8 complete).

| Step | File | Action | Status |
|------|------|--------|--------|
| 0.1 | `eval/metrics.py` | Vectorize `pairwise_f1` using contingency matrix | DONE |
| 0.2 | `eval/metrics.py` | Add size guard to `bcubed_f1` (warn if n > 5000) | DONE |
| 0.3 | `eval/reports.py` | Add size guard or refactor `build_failure_case_bundle` | DONE |
| 0.4 | `match/features.py` | Fix `normalize_similarity_output` to return per-threshold channels or pick one explicitly | DONE |
| 0.5 | `main.py` | Fix `max_total=max(...)` → `max_total=caps.val_max_total` in validation subset | DONE |
| 0.6 | `local_kornia.py` | Add failure-rate threshold (abort if >20% extraction failures) | DONE |
| 0.7 | `config.py` | Add warning/error for unknown config keys in `_update_dataclass` | DONE |
| 0.8 | `utils.py` | Add `torch.backends.cudnn.deterministic = True` in `set_seed` | DONE |

### Phase 1 — Add Missing Metrics (required before any experiments)

Status: **PARTIAL** (4/6 complete).

| Step | File | Action | Status |
|------|------|--------|--------|
| 1.1 | `eval/metrics.py` | Add `recall_at_k(knn_indices, labels, k)` | DONE |
| 1.2 | `eval/metrics.py` | Add `singleton_rate(labels)` | TODO |
| 1.3 | `eval/metrics.py` | Add `cluster_size_stats(labels) → dict` (min/median/max/top-10) | TODO |
| 1.4 | New: `eval/calibration_eval.py` | Add `expected_calibration_error`, `brier_score` | DONE |
| 1.5 | New: `eval/graph_diagnostics.py` | Add `cross_identity_edge_rate`, `bridge_risk_count` | DONE |
| 1.6 | `eval/__init__.py` | Export all new functions | DONE |

### Phase 3 — Refactor `main.py` into Stages

This is the most impactful refactor. Create `src/animalclef_pipeline/stages/`:

Status: **DONE**.

| Step | New File | Contents | Status |
|------|----------|----------|--------|
| 3.1 | `stages/__init__.py` | Stage enum, pipeline runner | DONE |
| 3.2 | `stages/embed_stage.py` | `run_embedding(cfg, meta_df, root, pre_transform) → (sim01, per_model)` | DONE |
| 3.3 | `stages/shortlist_stage.py` | `run_shortlist(sim01, cfg) → (knn_idx, pairs, local_pairs)` | DONE |
| 3.4 | `stages/local_match_stage.py` | `run_local_matching(cfg, meta_df, root, pairs, pre_transform) → dict[str, ndarray]` | DONE |
| 3.5 | `stages/calibrate_stage.py` | `fit_calibrators(cfg, ...) → calibrators` and `apply_calibrators(raw, calibrators) → calibrated` | DONE |
| 3.6 | `stages/fuse_stage.py` | `run_fusion(cfg, global_sim, local_sims, labels) → fused_sim` | DONE |
| 3.7 | `stages/cluster_stage.py` | `run_clustering(cfg, fused_sim, labels) → (pred, params)` | DONE |
| 3.8 | `stages/evaluate_stage.py` | `compute_all_metrics(y_true, y_pred, knn_indices, pairs, sim) → dict` | DONE |
| 3.9 | `main.py` | Rewrite `run_pipeline` as thin orchestrator calling stage functions | DONE |

After this refactor, an "embedding-only" experiment becomes:
```python
sim01, _ = run_embedding(cfg, meta_df, root, pre_transform)
knn_idx, pairs, _ = run_shortlist(sim01, cfg)
pred, params = run_clustering(cfg, sim01, None)  # no local
metrics = compute_all_metrics(y_true, pred, knn_idx, pairs, sim01)
```

### Phase 4 — Add Cross-Fold Runner

Status: **DONE**.

| Step | File | Action | Status |
|------|------|--------|--------|
| 4.1 | New: `runners/__init__.py` | Package init | DONE |
| 4.2 | New: `runners/cross_val.py` | Iterate folds 0..n-1, collect metrics, compute aggregates | DONE |
| 4.3 | New: `runners/pair_benchmark.py` | Build fixed pair set, evaluate matchers as classifiers | DONE |
| 4.4 | New: `runners/embedding_only.py` | Lightweight runner for Phases A/B/C | DONE |
| 4.5 | `__main__.py` | Add subcommands: `run`, `cross-val`, `pair-bench`, `embed-only` | DONE |

CLI would become:
```bash
python -m animalclef_pipeline run --config config.yaml           # single fold
python -m animalclef_pipeline cross-val --config config.yaml     # all folds
python -m animalclef_pipeline pair-bench --config config.yaml    # matcher eval
python -m animalclef_pipeline embed-only --config config.yaml    # phases A/B/C
```

### Phase 5 — Add Gating and Connected Components

Status: **DONE**.

| Step | File | Action | Status |
|------|------|--------|--------|
| 5.1 | `config.py` | Add `GatingConfig` dataclass with `enabled`, `low`, `high` | DONE |
| 5.2 | New: `match/gating.py` | `gate_pairs(pairs, sim, low, high) → filtered_pairs` | DONE |
| 5.3 | `stages/local_match_stage.py` | Apply gating before local matching | DONE |
| 5.4 | New: `cluster/components.py` | `cluster_with_connected_components(sim01, threshold)` | DONE |
| 5.5 | `cluster/dispatch.py` | Register `"components"` in dispatch | DONE |

### Phase 6 — Add Config Validation

Status: **DONE**.

| Step | File | Action | Status |
|------|------|--------|--------|
| 6.1 | `config.py` | Add `PipelineConfig.validate()` method | DONE |
| 6.2 | `config.py` | Check `b <= k`, grid non-empty, method values valid | DONE |
| 6.3 | `config.py` | Warn on unused/unknown YAML keys | DONE |
| 6.4 | `main.py` | Call `cfg.validate()` at start of `run_pipeline` | DONE |

### Phase 7 — Create Experiment Configs

Status: **TODO**.

With the above infrastructure, create one config per experiment:

```
experiments/
  A0-baseline-mega/config.yaml       # MegaDescriptor only, no local
  A1-baseline-miew/config.yaml       # MiewID + MegaDescriptor, no local
  B0-views-raw/config.yaml           # raw preprocessing
  B0-views-crop/config.yaml          # crop_black
  B0-views-mask/config.yaml          # masked_rgb
  C0-shortlist-k20/config.yaml       # k=20
  C0-shortlist-k50/config.yaml       # k=50
  C0-shortlist-k100/config.yaml      # k=100
  D2-matcher-aliked/config.yaml      # ALIKED+LG only
  D2-matcher-disk/config.yaml        # DISK+LG only
  D2-matcher-sp/config.yaml          # SuperPoint+LG only
  D3-gating-sweep/config.yaml        # gating enabled
  E0-calib-none/config.yaml          # no calibration
  E0-calib-isotonic/config.yaml      # isotonic
  E0-calib-platt/config.yaml         # platt
  E1-fusion-equal/config.yaml        # equal_average
  E1-fusion-logistic/config.yaml     # logistic
  E1-fusion-xgboost/config.yaml      # xgboost
  F-cluster-agglo/config.yaml        # agglomerative
  F-cluster-leiden/config.yaml       # leiden
  F-cluster-hdbscan/config.yaml      # hdbscan
  F-cluster-components/config.yaml   # connected components
```

Each config inherits from a base and overrides only the relevant section. Create a `base.yaml` and use YAML anchors or a config inheritance mechanism.

---

## Part 6: Priority Order (Remaining Work)

Current next priorities based on implementation status:

1. Complete Phase 1.2 and 1.3: add `singleton_rate` and `cluster_size_stats`.
2. Complete Phase 7 experiment config matrix (or trim to the exact experiments you still plan to run).

---

## Part 7: Additional Code Quality Notes

### 7.1 — No tests

There are zero test files. At minimum, add:
- `tests/test_metrics.py` — verify pairwise_f1, bcubed_f1, recall_at_k against known inputs
- `tests/test_config.py` — verify YAML loading, unknown key detection
- `tests/test_splits.py` — verify no identity leakage in CV splits
- `tests/test_calibration.py` — verify isotonic/platt on synthetic data

### 7.2 — No type checking or linting configured

No `mypy.ini`, `ruff.toml`, or `.pre-commit-config.yaml`. For a repo this size, add at minimum:
```toml
# pyproject.toml
[tool.ruff]
line-length = 120
select = ["E", "F", "W", "I"]
```

### 7.3 — AGENTS context

`AGENTS.md` is now present and actively used; keep it aligned with the current architecture as modules evolve.

### 7.4 — SBATCH template hardcodes absolute paths

`experiments/000-template/train.sbatch` has hardcoded paths like `/mnt/beegfs/projects/esmit61/...`. This should use environment variables or relative paths computed from `$SLURM_SUBMIT_DIR`.

### 7.5 — `proposal.md` and `results.md` templates list "anthony" as author

These should be parameterized or corrected.

---

## Appendix A: Quick Reference — What Each Experiment Phase Needs

| Phase | Runner Needed | Metrics Needed | Config Fields Needed | New Code Needed |
|-------|--------------|----------------|---------------------|-----------------|
| A0/A1 | `embed-only` or `cross-val` | ARI, Recall@K, cluster stats | `local.skip_matching` (or `embed-only` runner) | Recall@K function |
| B0 | `embed-only` | ARI, Recall@K | Already have `preprocessing.dataset_modes` | Multi-view support (optional) |
| C0 | `embed-only` | ARI, Recall@K, #edges | `retrieval.k` sweep | None (config change) |
| D1/D2 | `pair-bench` | ROC-AUC, PR-AUC, timing | Pair benchmark config | `pair_benchmark.py` runner |
| D3 | `cross-val` | ARI | `local.gating.*` | `gating.py` |
| E0 | `cross-val` | ARI, ECE, Brier | `calibration.method` | `calibration_eval.py` |
| E1 | `cross-val` | ARI | `fusion.method` | None (config change) |
| F | `cross-val` | ARI, merge/split, singleton rate | `clustering.method` | `components.py` |

## Appendix B: Recommended Final Directory Structure

```
src/animalclef_pipeline/
├── __init__.py
├── __main__.py              # CLI with subcommands
├── config.py                # All dataclasses + load + validate
├── utils.py                 # Seeds, hashing, git info
├── logging.py               # Shared logger (replaces duplicated local _log functions)
│
├── stages/                  # Pipeline stages (fit/transform pattern)
│   ├── __init__.py
│   ├── embed_stage.py
│   ├── shortlist_stage.py
│   ├── local_match_stage.py
│   ├── calibrate_stage.py
│   ├── fuse_stage.py
│   ├── cluster_stage.py
│   └── evaluate_stage.py
│
├── runners/                 # Orchestrators
│   ├── __init__.py
│   ├── cross_val.py         # K-fold aggregation
│   ├── pair_benchmark.py    # Matcher classifier eval
│   └── embedding_only.py    # Fast path for Phases A/B/C
│
├── data/                    # (unchanged)
├── preprocess/              # (unchanged)
├── embed/                   # (unchanged)
├── shortlist/               # (unchanged)
├── match/
│   ├── gating.py            # NEW: pair gating
│   └── ...                  # (unchanged)
├── calibrate/               # (unchanged)
├── fusion/                  # (unchanged)
├── graph/                   # (unchanged)
├── cluster/
│   ├── components.py        # NEW: connected components
│   └── ...                  # (unchanged)
├── eval/
│   ├── calibration_eval.py  # NEW: ECE, Brier
│   ├── graph_diagnostics.py # NEW: edge analysis
│   ├── pair_benchmark.py    # NEW: ROC/PR-AUC for matchers
│   └── ...                  # (unchanged)
├── submission/              # (unchanged)
└── experiment_log.py        # NEW: structured run logging
```
