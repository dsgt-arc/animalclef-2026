# Minimal ARI-Focused Fixes (No RANSAC)

Status: proposed only  
Scope: minimal changes to improve ARI stability and reduce over-segmentation drift on salamanders without changing your overall pipeline design.

This document is intentionally practical: each change includes

- what symptom it addresses in your runs,
- why it happens technically,
- why you should make it (for ARI and iteration speed),
- expected tradeoffs,
- a tiny validation check,
- a minimal code diff.

## 1) Deterministic KNN Tie Handling

### What this fixes in your runs
You have repeated configurations with materially different outcomes (for example `b100-k200-mutual` reruns differ in ARI and cluster count). This is visible in your logs under `experiments/salamander/005-retrieval-graph-sweep/artifacts/.../run-*.log`.

### Why this happens
After isotonic calibration, many similarity scores collapse to the same value. With many ties, `np.argpartition`/`np.argsort` does not guarantee a stable neighbor ordering for tied scores. Small ordering differences propagate into different top-B pair sets, then into different local edge evidence, then into different agglomerative merges.

### Why you should do this
- Reproducibility: this is the cheapest way to cut run-to-run variance without changing model quality.
- Better sweeps: you will trust ablation differences more (currently some of your spread is ranking noise, not real signal).
- Submission confidence: stable ARI across reruns is more important than a single best run.

### Expected impact
- Primary: lower variance across reruns.
- Secondary: little/no runtime cost change.
- ARI mean might move slightly, but the main win is confidence in comparisons.

### Tradeoffs
- Tiny extra CPU work per row due to deterministic lexicographic ordering.

### Quick validation
Run same config twice with same seed and verify identical `test_local_pairs` and near-identical `clusters.csv`.

### Minimal diff
File: `src/animalclef_pipeline/retrieval.py`

```diff
--- a/src/animalclef_pipeline/retrieval.py
+++ b/src/animalclef_pipeline/retrieval.py
@@ -14,9 +14,13 @@ def build_knn_from_similarity(sim01: np.ndarray, k: int) -> tuple[np.ndarray, n
     row = np.arange(n)[:, None]
     scores = work[row, idx]
 
-    order = np.argsort(scores, axis=1)[:, ::-1]
-    idx = np.take_along_axis(idx, order, axis=1)
-    scores = np.take_along_axis(scores, order, axis=1)
+    # Deterministic tie-break:
+    # 1) higher score first, 2) lower neighbor index first
+    order = np.empty_like(idx, dtype=np.int32)
+    for r in range(n):
+        order[r] = np.lexsort((idx[r], -scores[r]))
+    idx = np.take_along_axis(idx, order, axis=1)
+    scores = np.take_along_axis(scores, order, axis=1)
     return idx.astype(np.int32), scores.astype(np.float32)
```

## 2) Structured HAC + ARI Tie-Break Toward Recall

### What this fixes in your runs
You already compute sparse retrieval/local evidence (`top-B` over KNN), but final agglomerative clustering still uses a dense all-pairs distance matrix. This contributes to conservative splitting and unstable threshold behavior.

### Why this happens
Your current setup gives strong evidence only on shortlisted edges, but HAC still sees every pair. Unverified pairwise distances can dominate merges/splits depending on global score calibration quirks. Also, threshold tuning is ARI-only; when ARI ties are close, it can choose highly fragmented solutions with similar ARI.

### Why you should do this
- Align decision stage with your retrieval design: if shortlist defines plausible edges, clustering should respect that graph.
- Reduce over-fragmentation while keeping ARI as primary objective.
- Make threshold choice less arbitrary in near-tie regions by preferring slightly better pairwise recall.

### Expected impact
- Usually fewer pathological singleton spikes at similar ARI.
- Better stability of chosen threshold across reruns.
- More interpretable behavior when increasing `b`/`k`.

### Tradeoffs
- Slightly different clustering behavior than current dense HAC baseline.
- If connectivity is too sparse, recall can be capped (this is controlled by your `k/b/mutual_knn`).

### Quick validation
Compare old vs new on one fixed config:
- ARI should be comparable,
- singleton count should be less erratic,
- selected threshold should be less frequently at extreme grid points.

### Minimal diff
File: `src/animalclef_pipeline/cluster_agglo.py`

```diff
--- a/src/animalclef_pipeline/cluster_agglo.py
+++ b/src/animalclef_pipeline/cluster_agglo.py
@@ -1,8 +1,24 @@
 from __future__ import annotations
 
 import numpy as np
+from scipy.sparse import coo_matrix, csr_matrix
 from sklearn.cluster import AgglomerativeClustering
 from sklearn.metrics import adjusted_rand_score
+from .eval import pairwise_f1
+
+
+def build_connectivity_from_pairs(
+    n_nodes: int,
+    pairs: list[tuple[int, int]] | None,
+) -> csr_matrix | None:
+    if not pairs:
+        return None
+    rows = np.empty(len(pairs) * 2, dtype=np.int32)
+    cols = np.empty(len(pairs) * 2, dtype=np.int32)
+    t = 0
+    for i, j in pairs:
+        rows[t], cols[t] = i, j
+        rows[t + 1], cols[t + 1] = j, i
+        t += 2
+    return coo_matrix((np.ones(rows.shape[0], dtype=np.int8), (rows, cols)), shape=(n_nodes, n_nodes)).tocsr()
 
-def cluster_with_agglomerative(sim01: np.ndarray, threshold: float) -> np.ndarray:
+def cluster_with_agglomerative(sim01: np.ndarray, threshold: float, connectivity: csr_matrix | None = None) -> np.ndarray:
     dist = np.clip(1.0 - sim01, 0.0, 1.0).astype(np.float32)
     np.fill_diagonal(dist, 0.0)
     model = AgglomerativeClustering(
@@ -10,17 +26,35 @@ def cluster_with_agglomerative(sim01: np.ndarray, threshold: float) -> np.ndarr
         metric="precomputed",
         linkage="average",
         distance_threshold=float(threshold),
+        connectivity=connectivity,
     )
     return model.fit_predict(dist)
 
-def tune_agglo_threshold(sim01: np.ndarray, labels_int: np.ndarray, grid: list[float]) -> tuple[float, float]:
+def tune_agglo_threshold(
+    sim01: np.ndarray,
+    labels_int: np.ndarray,
+    grid: list[float],
+    connectivity: csr_matrix | None = None,
+    ari_tie_margin: float = 0.002,
+) -> tuple[float, float]:
     best_ari = -1e9
+    best_recall = -1e9
+    best_n_clusters = 10**9
     best_thr = float(grid[0])
     for thr in grid:
-        pred = cluster_with_agglomerative(sim01, threshold=float(thr))
+        pred = cluster_with_agglomerative(sim01, threshold=float(thr), connectivity=connectivity)
         ari = adjusted_rand_score(labels_int, pred)
-        if ari > best_ari:
+        _, recall, _ = pairwise_f1(labels_int, pred)
+        n_clusters = int(np.unique(pred).shape[0])
+        if (
+            ari > best_ari + ari_tie_margin
+            or (
+                abs(ari - best_ari) <= ari_tie_margin
+                and (recall > best_recall + 1e-12 or (abs(recall - best_recall) <= 1e-12 and n_clusters < best_n_clusters))
+            )
+        ):
             best_ari = float(ari)
+            best_recall = float(recall)
+            best_n_clusters = n_clusters
             best_thr = float(thr)
     return best_ari, best_thr
```

File: `src/animalclef_pipeline/main.py`

```diff
--- a/src/animalclef_pipeline/main.py
+++ b/src/animalclef_pipeline/main.py
@@ -11,7 +11,7 @@ import pandas as pd
 from sklearn.metrics import adjusted_rand_score
 
 from .calibration import apply_calibrator, fit_isotonic_from_pairs, sample_calibration_pairs
-from .cluster_agglo import cluster_with_agglomerative, tune_agglo_threshold
+from .cluster_agglo import build_connectivity_from_pairs, cluster_with_agglomerative, tune_agglo_threshold
@@ -261,6 +261,7 @@ def run_pipeline(cfg: PipelineConfig) -> Path:
             val_knn_idx, val_knn_scores = build_knn_from_similarity(val_global, k=cfg.retrieval.k)
             val_pairs = build_pairs_from_knn(val_knn_idx, mutual=cfg.retrieval.mutual_knn)
             val_pairs_n = len(val_pairs)
+            val_connectivity = build_connectivity_from_pairs(len(val_df), val_pairs)
@@ -337,7 +338,7 @@ def run_pipeline(cfg: PipelineConfig) -> Path:
                 _log(f"[{ds_name}] Tuning agglomerative threshold")
                 t0 = time.perf_counter()
                 ari_agglo, agglo_thr = tune_agglo_threshold(
-                    fused_val, y_val_int, cfg.clustering.agglo_threshold_grid
+                    fused_val, y_val_int, cfg.clustering.agglo_threshold_grid, connectivity=val_connectivity
                 )
@@ -344,7 +345,7 @@ def run_pipeline(cfg: PipelineConfig) -> Path:
-                val_pred = cluster_with_agglomerative(fused_val, agglo_thr)
+                val_pred = cluster_with_agglomerative(fused_val, agglo_thr, connectivity=val_connectivity)
@@ -367,7 +368,7 @@ def run_pipeline(cfg: PipelineConfig) -> Path:
                 ari_agglo, agglo_thr = tune_agglo_threshold(
-                    fused_val, y_val_int, cfg.clustering.agglo_threshold_grid
+                    fused_val, y_val_int, cfg.clustering.agglo_threshold_grid, connectivity=val_connectivity
                 )
@@ -398,6 +399,7 @@ def run_pipeline(cfg: PipelineConfig) -> Path:
         test_pairs = build_pairs_from_knn(test_knn_idx, mutual=cfg.retrieval.mutual_knn)
         test_pairs_n = len(test_pairs)
+        test_connectivity = build_connectivity_from_pairs(len(test_df), test_pairs)
@@ -438,7 +440,7 @@ def run_pipeline(cfg: PipelineConfig) -> Path:
-        pred = cluster_with_agglomerative(fused_test, threshold=agglo_thr)
+        pred = cluster_with_agglomerative(fused_test, threshold=agglo_thr, connectivity=test_connectivity)
```

## 3) Safe Fallback When a Channel Has No Calibrator

### What this fixes in your runs
This is mostly a guardrail: if a channel calibrator is missing, raw local count scales (0..hundreds or more) can leak into fusion and distort weighting/alpha behavior.

### Why this happens
`apply_calibrator` currently returns raw matrix unchanged when calibrator is `None`. For count-based local channels that are not normalized, this violates the assumption that channels are in comparable probability-like scales.

### Why you should do this
- Prevent rare but severe failure modes during partial/fast runs.
- Avoid wasting cluster jobs due to one calibration miss.
- Keep the fusion objective consistent with its assumptions.

### Expected impact
- Usually no change when calibration succeeds.
- Significant robustness improvement when calibration is skipped/fails.

### Tradeoffs
- Fallback min-max normalization is weaker than proper isotonic calibration (but safer than unbounded raw counts).

### Quick validation
Force one channel calibrator to `None` in a test run and confirm outputs stay bounded and no channel dominates solely by scale.

### Minimal diff
File: `src/animalclef_pipeline/calibration.py`

```diff
--- a/src/animalclef_pipeline/calibration.py
+++ b/src/animalclef_pipeline/calibration.py
@@ -112,7 +112,22 @@ def fit_isotonic_from_pairs(
 def apply_calibrator(matrix: np.ndarray, calibrator: IsotonicCalibrator | None) -> np.ndarray:
     if calibrator is None:
-        return matrix.astype(np.float32)
+        out = matrix.astype(np.float32).copy()
+        finite = np.isfinite(out)
+        if not finite.any():
+            return out
+        lo = float(np.nanmin(out[finite]))
+        hi = float(np.nanmax(out[finite]))
+        # Keep already calibrated [0,1] scores unchanged.
+        # Normalize only raw count-like channels when no calibrator exists.
+        if lo < 0.0 or hi > 1.0:
+            if hi <= lo + 1e-12:
+                out[finite] = 0.0
+            else:
+                out[finite] = (out[finite] - lo) / (hi - lo)
+                out[finite] = np.clip(out[finite], 0.0, 1.0)
+        return out
 
     out = matrix.copy().astype(np.float32)
     finite = np.isfinite(out)
```

## 4) Hard-Disable RANSAC (Requested)

### What this fixes in your runs
You explicitly do not want RANSAC. This removes a known instability path and keeps channel behavior consistent.

### Why this happens
RANSAC-based collectors can be brittle on low-overlap or noisy local matches. You already observed this on salamanders; most of your successful sweeps use `use_ransac_collector=false`.

### Why you should do this
- Consistency with your current best-performing stable setup.
- Fewer run failures and less config drift.
- Cleaner experiment interpretation (no hidden collector mode change).

### Expected impact
- Better stability and easier reproducibility.
- Possible small drop in geometric strictness, but your current ARI results indicate non-RANSAC is already preferred.

### Tradeoffs
- You lose a geometric filtering option for future non-salamander use cases.

### Quick validation
Confirm no code path imports or instantiates `CollectCountsRansac` and all runs report `use_ransac_collector=false`.

### Minimal diffs
File: `src/animalclef_pipeline/local_wildlife_tools.py`

```diff
--- a/src/animalclef_pipeline/local_wildlife_tools.py
+++ b/src/animalclef_pipeline/local_wildlife_tools.py
@@ -76,14 +76,10 @@ def build_wildlife_tools_channels(cfg: LocalConfig, device: str) -> dict[str, Callable[..., Any]]:
-    from wildlife_tools.similarity import CollectCounts, CollectCountsRansac, MatchLOFTR, MatchLightGlue, SimilarityPipeline
+    from wildlife_tools.similarity import CollectCounts, MatchLOFTR, MatchLightGlue, SimilarityPipeline
@@
-    if cfg.use_ransac_collector:
-        collector = CollectCountsRansac(ransacReprojThreshold=1.0, confidence=0.999, maxIters=100)
-    else:
-        collector = CollectCounts(thresholds=tuple(cfg.count_thresholds))
+    collector = CollectCounts(thresholds=tuple(cfg.count_thresholds))
```

File: `src/animalclef_pipeline/config.py`

```diff
--- a/src/animalclef_pipeline/config.py
+++ b/src/animalclef_pipeline/config.py
@@ -94,7 +94,7 @@ class LocalConfig:
     kornia_max_kp: int = 2048
     pair_batch_size: int = 256
     pair_num_workers: int = 4
-    use_ransac_collector: bool = True
+    use_ransac_collector: bool = False
     count_thresholds: list[float] = field(default_factory=lambda: [0.3, 0.5, 0.7])
```

File: `experiments/000-template/config.yaml`

```diff
--- a/experiments/000-template/config.yaml
+++ b/experiments/000-template/config.yaml
@@ -61,7 +61,7 @@ local:
   kornia_max_kp: 2048
   pair_batch_size: 256
   pair_num_workers: 4
-  use_ransac_collector: true
+  use_ransac_collector: false
   count_thresholds: [0.3, 0.5, 0.7]
```

## References

- wildlife-tools WildFusion/SimilarityPipeline docs: https://wildlifedatasets.github.io/wildlife-tools/sim_wildfusion/
- wildlife-tools matching docs (LightGlue/LoFTR): https://wildlifedatasets.github.io/wildlife-tools/sim_matching/
- Kornia local features (DISK, matching, recommendations): https://kornia.readthedocs.io/en/latest/feature.html
- scikit-learn AgglomerativeClustering (`precomputed`, `connectivity`, `distance_threshold`): https://scikit-learn.org/stable/modules/generated/sklearn.cluster.AgglomerativeClustering.html
- NumPy `argpartition` ordering caveat: https://numpy.org/doc/2.1/reference/generated/numpy.argpartition.html
