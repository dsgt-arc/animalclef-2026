# Powell Fusion Optimization: Connectivity-Objective Mismatch Risk

**Date**: 2026-02-22  
**Scope**: `src/animalclef_pipeline/fusion.py`, `src/animalclef_pipeline/main.py`  
**Status**: analysis + proposed patch (not yet applied to `src/`)

## Executive Summary

There is a real objective mismatch in the current fusion optimizer flow:

- During Powell optimization, `weights` and `alpha` are selected by maximizing ARI under **unconstrained** agglomerative clustering (`connectivity=None`).
- During final validation/test clustering, predictions are produced under **connectivity-constrained** agglomerative clustering (KNN graph connectivity).

This means we currently optimize on one clustering problem and deploy on another.  
The risk is not a crash; it is suboptimal weight/alpha selection and less reliable transfer from tuned validation behavior to final constrained clustering behavior.

## What The Mismatch Is

### Current code path

1. `main.py` builds `val_connectivity` from the validation KNN graph.
2. `main.py` calls `optimize_weights_powell(...)` **without** passing connectivity.
3. Inside `optimize_weights_powell`, the objective repeatedly calls:
   - `tune_agglo_threshold(combined, labels_int, threshold_grid)` (no connectivity).
4. After Powell returns, `main.py` tunes threshold again with:
   - `tune_agglo_threshold(..., connectivity=val_connectivity)`.
5. Final validation/test clustering uses connectivity-constrained agglomerative clustering.

So threshold is eventually re-tuned under connectivity, but weight/alpha search was already performed under a different objective.

Code references in the current tree:

- `src/animalclef_pipeline/main.py:283` (`val_connectivity` creation)
- `src/animalclef_pipeline/main.py:328` (`optimize_weights_powell(...)` call without connectivity)
- `src/animalclef_pipeline/main.py:360` (post-optimization threshold tuning with connectivity)
- `src/animalclef_pipeline/fusion.py:96` (optimizer objective calls `tune_agglo_threshold` without connectivity)
- `src/animalclef_pipeline/fusion.py:126` (final optimizer return path calls `tune_agglo_threshold` without connectivity)

### Why this matters mathematically

Let:

- `J_unconstrained(w, a)` = best ARI after threshold search when `connectivity=None`
- `J_constrained(w, a)` = best ARI after threshold search when `connectivity=KNN_graph`

Powell currently maximizes `J_unconstrained`.  
Deployment quality depends on `J_constrained`.  
In general, `argmax J_unconstrained != argmax J_constrained`.

## External API Evidence (Why This Is Not Equivalent)

### Scikit-learn agglomerative connectivity behavior

`AgglomerativeClustering(connectivity=...)` explicitly constrains which clusters can merge; `None` is unstructured hierarchical clustering.  
Official docs also describe connectivity as defining neighboring samples and show materially different behavior in structured-vs-unstructured examples.

- API reference:  
  https://scikit-learn.org/stable/modules/generated/sklearn.cluster.AgglomerativeClustering.html
- Example and explanation of connectivity constraints affecting merges/results:  
  https://scikit-learn.org/stable/auto_examples/cluster/plot_ward_structured_vs_unstructured.html

For this pipeline, this is exactly the switch between:

- unconstrained merges in optimizer objective
- KNN-graph-constrained merges in final clustering

### SciPy Powell behavior

Powell in SciPy optimizes exactly the scalar objective function you provide (`fun(x)`), using only function evaluations and line searches.  
If the objective omits connectivity effects, Powell cannot optimize for them.

- SciPy `minimize` API (`fun` is minimized):  
  https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.optimize.minimize.html
- SciPy Powell method details:  
  https://docs.scipy.org/doc/scipy-1.17.0/reference/optimize.minimize-powell.html

## Why Change It

### 1. Align optimization with deployment

The clean principle is: tune using the same clustering regime used for final predictions.  
Here that regime is connectivity-constrained agglomerative clustering.

### 2. Reduce silent selection bias in `weights`/`alpha`

Even though final threshold is re-tuned with connectivity, `weights`/`alpha` were already selected under a different objective.  
That can bias channel weights toward similarity patterns that only work well when unconstrained merges are allowed.

### 3. Improve interpretability of fusion diagnostics

`ari_agglo_tuned` returned by optimizer currently reflects unconstrained clustering.  
Passing connectivity makes this value directly meaningful under the actual graph-constrained validation setting.

## Proposed Patch (Minimal, Backward-Compatible)

### Design

- Add optional `connectivity` parameter to `optimize_weights_powell(...)`.
- Use it in all internal `tune_agglo_threshold(...)` calls.
- Pass `val_connectivity` from `main.py` into `optimize_weights_powell(...)`.
- Keep default `None` for backward compatibility with any other callers.

### Unified diff

```diff
diff --git a/src/animalclef_pipeline/fusion.py b/src/animalclef_pipeline/fusion.py
--- a/src/animalclef_pipeline/fusion.py
+++ b/src/animalclef_pipeline/fusion.py
@@ -2,6 +2,7 @@ from __future__ import annotations
 
 import numpy as np
 from scipy.optimize import minimize
+from scipy.sparse import csr_matrix
 
 from .cluster_agglo import tune_agglo_threshold
 
@@ -59,11 +60,12 @@ def optimize_weights_powell(
     entropy_reg: float,
     num_restarts: int,
     seed: int,
+    connectivity: csr_matrix | None = None,
 ) -> tuple[dict[str, float], float, float, float]:
     if not channel_matrices:
-        best_ari, best_thr = tune_agglo_threshold(global_sim01, labels_int, threshold_grid)
+        best_ari, best_thr = tune_agglo_threshold(global_sim01, labels_int, threshold_grid, connectivity=connectivity)
         return {}, alpha_initial, best_ari, best_thr
 
@@ -93,7 +95,7 @@ def optimize_weights_powell(
         w, alpha = unpack(params)
         weight_dict = {name: float(w[i]) for i, name in enumerate(names)}
         combined = combine_global_local(global_sim01, channel_matrices, weight_dict, alpha)
-        ari, _ = tune_agglo_threshold(combined, labels_int, threshold_grid)
+        ari, _ = tune_agglo_threshold(combined, labels_int, threshold_grid, connectivity=connectivity)
         entropy = -float(np.sum(w * np.log(np.clip(w, 1e-12, 1.0))))
         return -(float(ari) + entropy_lambda * entropy)
 
@@ -123,6 +125,6 @@ def optimize_weights_powell(
     w, alpha = unpack(best_params)
     weight_dict = {name: float(w[i]) for i, name in enumerate(names)}
     combined = combine_global_local(global_sim01, channel_matrices, weight_dict, alpha)
-    best_ari, best_thr = tune_agglo_threshold(combined, labels_int, threshold_grid)
+    best_ari, best_thr = tune_agglo_threshold(combined, labels_int, threshold_grid, connectivity=connectivity)
     return weight_dict, alpha, best_ari, best_thr

diff --git a/src/animalclef_pipeline/main.py b/src/animalclef_pipeline/main.py
--- a/src/animalclef_pipeline/main.py
+++ b/src/animalclef_pipeline/main.py
@@ -338,6 +338,7 @@ def run_pipeline(cfg: PipelineConfig) -> Path:
                         entropy_reg=cfg.fusion.entropy_reg,
                         num_restarts=cfg.fusion.num_restarts,
                         seed=cfg.experiment.seed,
+                        connectivity=val_connectivity,
                     )
                     _log(f"[{ds_name}] Fusion weight optimization done in {time.perf_counter() - t0:.1f}s")
                     fused_val = combine_global_local(val_global, val_local, weights=weights, alpha=alpha)
```

## Expected Impact

### Behavioral

- `weights` and `alpha` can change (this is expected and desired).
- `ari_agglo_tuned` becomes aligned with constrained clustering.
- Final selected threshold may change modestly due different optimized fusion parameters.

### Runtime

- Small increase or neutral in optimizer cost per objective call (same algorithm class, now with graph constraint applied in each threshold evaluation).
- No additional model inference or matching passes.

### Risk level

- **Medium**: results change, but in the direction of objective-consistency and better methodological correctness.
- **Low operational risk**: patch is local and backward-compatible.

## Validation Plan After Applying Patch

1. **Unit-level sanity**
   - Run one small dataset with fixed seed and verify no exceptions.
   - Confirm `summary.json` still writes all expected fields.
2. **Behavioral check**
   - Compare old vs new for one config (`mixed-all` recommended):
     - learned `weights`
     - `alpha`
     - `val.ari_selected`
     - Salamander cluster counts / singleton counts
3. **Regression guard**
   - Ensure `global-only` behavior is unchanged (`channel_matrices` empty path).

## Alternatives Considered

1. **No change**  
   Keep mismatch and rely on post-hoc threshold re-tuning.  
   Rejected because it still leaves `weights`/`alpha` tuned for a different clustering regime.

2. **Remove connectivity from final clustering**  
   Would align objectives but discard graph-structure prior and existing intended retrieval constraints.  
   Rejected.

3. **Jointly optimize with final threshold only once**  
   Could reduce duplicated tuning calls in `main.py`.  
   Good follow-up, but not required for correctness of the mismatch fix.

## References

1. Scikit-learn `AgglomerativeClustering` API (connectivity semantics, precomputed metric usage)  
   https://scikit-learn.org/stable/modules/generated/sklearn.cluster.AgglomerativeClustering.html
2. Scikit-learn structured vs unstructured hierarchical clustering example (connectivity changes clustering behavior)  
   https://scikit-learn.org/stable/auto_examples/cluster/plot_ward_structured_vs_unstructured.html
3. SciPy `minimize` API (`fun` objective definition)  
   https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.optimize.minimize.html
4. SciPy Powell method reference  
   https://docs.scipy.org/doc/scipy-1.17.0/reference/optimize.minimize-powell.html
