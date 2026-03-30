# Deep Research: Clustering-Agnostic Fusion Weight Optimization

**Date**: 2026-03-18
**Scope**: `users/evan/weighted-fusion-optimization`
**Primary Objective**: determine how to extend `powell_linear` so weight optimization works for all clustering backends, and identify better-supported alternatives for learning matcher weights

## Executive Conclusions

- The 2026-03-18 `src/` refactor implemented backend-agnostic weighted linear fusion. The canonical path is now `fusion.method=linear`, with `fusion.optimizer` selecting `powell`, `random_dirichlet`, or `differential_evolution`.
- Legacy `powell_linear` remains supported as a backward-compatible alias for `fusion.method=linear` with `fusion.optimizer=powell`.
- The generic clustering tuner now serves the weighted linear objective for `agglo`, `components`, `hdbscan`, and `leiden`.
- The harder question is not implementation but optimization quality. Powell is a reasonable low-dimensional black-box optimizer for `agglo` and probably `components`, but it is a weaker match for `hdbscan` and `leiden`, where the objective becomes more discontinuous and mixed discrete/continuous.
- The strongest public prior from WildFusion and AnimalCLEF 2025 is still: calibrate first, fuse second, and only use heavier learned fusion after the shortlist and single-channel local matchers are already strong.
- If the goal is "best weights for each matcher under each clustering backend," the most defensible comparison set is:
  - `powell_linear` generalized to all backends
  - a simple `random_dirichlet` search baseline
  - a global black-box optimizer such as `differential_evolution` or `CMA-ES`
  - `Optuna` TPE if joint search over weights plus backend-specific discrete hyperparameters is desired
  - existing `logistic` and `xgboost` as learned-fusion baselines, even though they are not simple weight optimizers

## Current Repo Reality

### What the code does today

- [config.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/src/animalclef_pipeline/config.py) accepts canonical `fusion.method=linear` plus `fusion.optimizer`, while keeping `powell_linear` as an alias.
- [weighted_sum.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/src/animalclef_pipeline/fusion/weighted_sum.py) now optimizes weighted linear fusion against the generic clustering tuner and exposes the SciPy-first optimizer set.
- [fuse_stage.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/src/animalclef_pipeline/stages/fuse_stage.py) no longer falls back to equal averaging for non-`agglo` backends when running weighted linear fusion.
- [cluster/dispatch.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/src/animalclef_pipeline/cluster/dispatch.py#L82) remains the single tuning entrypoint for `agglo`, `components`, `hdbscan`, and `leiden`.

### Implemented path

1. Keep the weight parameterization on the simplex.
2. Route the weighted linear objective through `tune_clustering_backend()`.
3. Support `powell`, `random_dirichlet`, and `differential_evolution` behind `fusion.optimizer`.
4. Report backend-neutral fusion objective fields while preserving the old `ari_agglo_tuned` key for the specific legacy-compatible `agglo + powell` case.

## What the External Sources Say

| Source | Relevant claim | Consequence for this repo |
|---|---|---|
| WildFusion paper | calibrated local and global scores should be fused on a common probabilistic scale; weighted averaging is the intended form | keep calibration central; weight search should act on calibrated channels when possible |
| wildlife-tools docs | calibration makes similarity scores interpretable as probabilities and enables effective ensembling | calibration is not optional cleanup; it is part of the fusion design |
| DataBoom 1st place | replaced plain averaging with learned weighted aggregation optimized using Powell | Powell-style late fusion is a real winner prior |
| webmaking 2nd place | WildFusion gave the largest gain, then XGBoost added more | learned fusion is justified, but only after a strong simple fusion base |
| SciPy Powell docs | Powell is derivative-free and uses only function values | acceptable for small black-box weight search |
| SciPy global optimizers | SHGO and differential evolution are available for global black-box optimization | global methods are viable when Powell gets trapped or the surface is jagged |
| scikit-learn calibration docs | sigmoid is better on small samples; isotonic is more flexible but can overfit | calibration choice should remain separate from weight search |
| Optuna TPE docs | TPE models good vs bad regions and supports mixed search spaces | useful when weights and backend hyperparameters should be searched together |
| CMA-ES docs | designed for difficult non-linear, non-convex, non-smooth black-box continuous optimization | strong candidate when the weight objective is rugged or higher-dimensional |

## Source-Backed Recommendations

### 1. Generalize the current Powell path first

- This is the cleanest change because the repo already has the backend-neutral clustering tuner.
- It preserves interpretability: the result is still "a convex combination of matcher scores."
- It gives an apples-to-apples comparison against the current best Salamander result, which was found with `powell_linear`.

### 2. Add a `random_dirichlet` baseline immediately

- Random search is a strong baseline for low-dimensional hyperparameter problems and is easy to parallelize.
- For matcher weights, a Dirichlet sampler is natural because the weights already live on the simplex.
- This baseline matters because it will tell you whether Powell is actually finding better regions or just exploiting a lucky initialization.

### 3. Add `differential_evolution` before more exotic methods

- It is a global optimizer from SciPy and better matched than Powell to rugged, discontinuous objectives.
- That matters most for `hdbscan` and `leiden`, where small changes in fused similarities can trigger step changes in the chosen clustering parameters or partition.
- It is the best "drop-in stronger black-box optimizer" if you want to stay inside SciPy.

### 4. Use `Optuna` TPE if you want joint search over weights and backend params

- TPE is attractive when the search space mixes continuous weights with discrete backend controls:
  - `hdbscan_min_cluster_size`
  - `hdbscan_min_samples`
  - `hdbscan_cluster_selection_method`
  - `leiden_resolution`
  - `leiden_min_edge_weight`
- This is the most natural path if you want the optimizer, not the fixed grid, to decide which backend settings pair best with which matcher weights.

### 5. Consider `CMA-ES` when the number of channels grows

- CMA-ES is explicitly designed for difficult non-linear, non-convex black-box continuous problems.
- It is a stronger continuous optimizer than Powell once the number of matcher channels rises or the surface becomes noisy.
- It is less compelling than TPE if you also want to optimize discrete backend parameters in the same study.

### 6. Treat `logistic` and `xgboost` as serious alternatives, not afterthoughts

- They do not just reweight channels; they learn interactions, missingness effects, and non-linear combinations.
- This is consistent with the strongest public AnimalCLEF 2025 learned-fusion result: webmaking's XGBoost stage improved on WildFusion.
- If the practical question is "what fusion method wins ARI," these should be in the benchmark, even if the user-facing story is less clean than linear weights.

### 7. Reserve multi-objective optimization for later

- If you eventually want a Pareto front over `ari_selected`, pairwise recall, singleton rate, or merge risk, a multi-objective sampler such as NSGA-II is reasonable.
- It is not the first thing to build here, because the repo's primary objective is still ARI.

## Ranked Optimizer Options

### Best near-term options

1. Generalized Powell
   - Best when:
     - few matcher channels
     - `agglo` or `components`
     - you want minimal code churn
   - Main risk:
     - local optimizer on a non-smooth objective

2. Random Dirichlet search
   - Best when:
     - you want a hard baseline
     - runs can be parallelized easily
   - Main risk:
     - sample inefficiency if each evaluation is expensive

3. Differential Evolution
   - Best when:
     - objective is rugged or restart-sensitive
     - backend is `hdbscan` or `leiden`
   - Main risk:
     - more evaluations than Powell

### Best medium-term options

4. Optuna TPE
   - Best when:
     - weights and backend hyperparameters should be tuned together
     - evaluations are expensive and you need sample efficiency
   - Main risk:
     - larger implementation footprint than SciPy-only changes

5. CMA-ES
   - Best when:
     - many continuous weights
     - objective is noisy, non-smooth, or non-convex
   - Main risk:
     - less natural for mixed discrete + continuous search

### Strong non-linear baselines

6. Logistic fusion
   - Best when:
     - you want calibrated, interpretable pairwise probabilities
     - dataset is not large enough to support a bigger model

7. XGBoost fusion
   - Best when:
     - you expect interactions between channels
     - channel availability and reliability vary by pair

## Recommended Repo Plan

### Phase 1: make the existing path backend-agnostic

- Replace the agglomerative-only inner objective with `tune_clustering_backend()`.
- Keep the current simplex parameterization and entropy regularization.
- Add backend-neutral reporting fields.

### Phase 2: benchmark optimizers, not just fusion methods

- On one frozen experiment pack, compare:
  - generalized Powell
  - random Dirichlet
  - differential evolution
- Keep:
  - same calibrated channels
  - same clustering backend
  - same fold split
  - same ARI-first evaluation

### Phase 3: only then broaden to joint search or learned fusion

- If `agglo` and `components` already stabilize, stop there.
- If `hdbscan` and `leiden` remain unstable or underperform, add:
  - Optuna TPE for joint weight + backend search
  - logistic and XGBoost as learned baselines

## What I Would Do Next

- Implement the generic backend objective first.
- Add `fusion.optimizer` as a separate config knob instead of overloading `fusion.method`.
- Start with:
  - `powell`
  - `random_dirichlet`
  - `differential_evolution`
- Benchmark them only on one finalized Salamander multichannel pack before rolling the change across the whole experiment tree.

## Sources

- WildFusion paper: https://arxiv.org/pdf/2408.12934
- wildlife-tools inference and calibration docs: https://wildlifedatasets.github.io/wildlife-tools/inference/
- DataBoom 1st place paper: https://ceur-ws.org/Vol-4038/paper_251.pdf
- webmaking 2nd place paper: https://ceur-ws.org/Vol-4038/paper_253.pdf
- SciPy Powell docs: https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.fmin_powell.html
- SciPy SHGO docs: https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.shgo.html
- SciPy COBYLA docs: https://docs.scipy.org/doc/scipy/reference/optimize.minimize-cobyla.html
- scikit-learn calibration docs: https://scikit-learn.org/stable/modules/calibration.html
- Optuna TPE docs: https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html
- Optuna NSGA-II docs: https://optuna.readthedocs.io/en/v4.6.0/reference/samplers/generated/optuna.samplers.NSGAIISampler.html
- CMA-ES overview: https://cma-es.github.io/index.html
- repo-local DataBoom walkthrough note: [animalclef-2025-databoom-1st-place-walkthrough.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/animalclef-2025/animalclef-2025-databoom-1st-place-walkthrough.md)
