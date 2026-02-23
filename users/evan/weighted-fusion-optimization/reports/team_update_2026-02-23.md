# AnimalCLEF 2026 Team Update (Meeting Draft)

Date: 2026-02-23  
Author: Evan  
Scope: `experiments/all/`, `src/animalclef_pipeline/`, and current Kaggle standing

## 1. Executive Summary

- I implemented and evaluated a weighted-fusion clustering pipeline inspired by the WildFusion stage from last year’s Webmaking system.
- We now have **22 completed full-dataset runs** in `experiments/all/` (plus 2 partial and 2 incomplete runs).
- Best local validation configuration is `003-budget-sweep/b300` with macro ARI `0.4988`.
- I submitted that run to Kaggle (`submission.csv` from `experiments/kaggle-submission-best-b300/`) and currently hold **2nd place** with public score **`0.34466`** (leaderboard snapshot fetched on **2026-02-23**).
- Main open issue: Salamander remains over-fragmented (many singletons) even in good runs.

![Pipeline Overview](assets/figures/fig00_pipeline_overview.png)

## 2. Quick Primer For New Team Members

### 2.1 What We Are Solving

For each dataset, we must group test images into identity clusters.  
Correct behavior is a balance:

- Merge images that are the same individual.
- Avoid merging different individuals.

### 2.2 What `wildlife-tools` gives us

`wildlife-tools` provides local-feature extractors/matchers and fusion utilities.  
In this project we use channels like SuperPoint/ALIKED/DISK + LightGlue and count verified matches.

Core references:

- https://wildlifedatasets.github.io/wildlife-tools/
- https://raw.githubusercontent.com/WildlifeDatasets/wildlife-tools/main/wildlife_tools/similarity/pairwise/lightglue.py
- https://raw.githubusercontent.com/WildlifeDatasets/wildlife-tools/main/wildlife_tools/similarity/wildfusion.py

### 2.3 What Kornia gives us

Kornia provides differentiable/local feature tools (KeyNet+AffNet+HardNet, DISK, AdaLAM, SMNN).  
In this pipeline we use `KeyNetAffNetHardNet` and `DISK.from_pretrained(...)`, then score pair similarity by match counts.

Core references:

- https://kornia.readthedocs.io/en/latest/feature.html
- https://kornia.readthedocs.io/en/latest/feature.html#kornia.feature.KeyNetAffNetHardNet
- https://kornia.readthedocs.io/en/latest/feature.html#kornia.feature.DISK.from_pretrained
- https://kornia.readthedocs.io/en/latest/feature.html#kornia.feature.match_adalam

### 2.4 What “WildFusion mean-average baseline” means

Conceptually:

- Compute global similarity.
- Compute multiple local similarity channels.
- Calibrate.
- Fuse with **equal averaging** across local channels.

In our codebase, this corresponds to `fusion.method: equal_average` (also aliased as `wildfusion_average`).

Our weighted variant replaces equal averaging with optimized channel weights + optimized alpha.

## 3. What We Adopted From 2025 Webmaking (paper_253)

Reference paper: https://ceur-ws.org/Vol-4038/paper_253.pdf

Important clarification:

- `paper_253` is the **2025 second-place** paper (Webmaking), not first place.
- First place in the same proceedings volume is `paper_251`.

Alignment with `paper_253`:

- Global retrieval + local verification channels.
- Isotonic-style calibration before fusion.
- Species/dataset-specific tuning.

What is different in our system:

- 2025 method was open-set recognition with multi-stage cascade.
- 2026 Kaggle task here is clustering quality.
- We optimize clustering metrics (ARI, pairwise F1, B-cubed), not open-set BAKS/BAUS.

Related method paper:

- WildFusion (framework context): https://arxiv.org/abs/2408.12934

## 4. Pipeline Implementation Review (`src/`)

Main flow:

- `src/animalclef_pipeline/main.py`: calibration -> validation tuning -> test clustering
- `src/animalclef_pipeline/retrieval.py`: KNN graph + top-`b` shortlist
- `src/animalclef_pipeline/local_wildlife_tools.py`: wildlife-tools channels
- `src/animalclef_pipeline/local_kornia.py`: Kornia channels
- `src/animalclef_pipeline/fusion.py`: equal/weighted fusion and Powell optimization
- `src/animalclef_pipeline/cluster_agglo.py`: agglomerative clustering with connectivity constraints

Code-level conclusion:

- I do **not** see a clear implementation bug that alone explains Salamander over-fragmentation.
- Observed behavior is consistent with data difficulty + conservative pairwise linking + shortlist constraints.

## 5. `experiments/all/` Results (Rigorous Summary)

Data source:

- `summary.json` + `clusters.csv` across experiment artifacts
- Aggregates written to:
  - `reports/assets/full_run_ranking.csv`
  - `reports/assets/salamander_diagnostics.csv`

### 5.1 Best Overall Full-Dataset Runs

![Top Runs](assets/figures/fig01_overall_ranking_macro_ari.png)

Top 5 by macro validation ARI (Lynx + Salamander + SeaTurtle):

| Rank | Experiment/Run | Macro ARI | Lynx | Salamander | SeaTurtle |
|---|---|---:|---:|---:|---:|
| 1 | `003-budget-sweep/b300` | 0.4988 | 0.3624 | 0.3888 | 0.7452 |
| 2 | `006-k-vs-all-neighbors-sweep/b100-k200-mutual` | 0.4865 | 0.3418 | 0.3746 | 0.7431 |
| 3 | `006-k-vs-all-neighbors-sweep/b100-k100-mutual` | 0.4790 | 0.3179 | 0.3615 | 0.7577 |
| 4 | `003-budget-sweep/b100` | 0.4741 | 0.3291 | 0.3479 | 0.7452 |
| 5 | `006-k-vs-all-neighbors-sweep/b050-k200-mutual` | 0.4655 | 0.2936 | 0.3599 | 0.7431 |

### 5.2 Per-Experiment Takeaways

| Group | Question | Best Run | Outcome |
|---|---|---|---|
| `001-descriptor-matcher-ari` | Which channel sets help most? | `mixed-all` | Multi-channel mix beats single-channel/global-only. |
| `002-fusion-wildfusion-vs-weighted` | Equal-average vs weighted fusion | `weighted-bagging-multi` | Weighted improves macro over equal-average (`0.4323` vs `0.3829`). |
| `003-budget-sweep` | Effect of shortlist budget `b` | `b300` | Highest macro ARI (`0.4988`), strongest overall local setting. |
| `004-powell-connectivity-objective-ablation` | Connectivity-aware objective | partial only | Salamander-only runs, very low ARI (~`0.11`), not promotable. |
| `005-b050-threshold-grid-expansion` | Wider threshold grid at `b=50` | `b050-grid-comprehensive` | Slight macro gain vs default; Salamander essentially unchanged. |
| `006-k-vs-all-neighbors-sweep` | Does larger `k` help beyond `b`? | `b100-k200-mutual` | `k=200` with `b=100` is strong; two `k=all` runs are incomplete. |

### 5.3 Budget and k/b behavior

![Budget Sweep](assets/figures/fig03_budget_sweep_tradeoff.png)
![k vs b Heatmap](assets/figures/fig04_k_vs_b_salamander_heatmap.png)

## 6. Why Are Salamander Clusters So High?

### 6.1 Evidence

Dataset identity structure (train split):

- `SalamanderID2025`: 1388 train images, 587 identities
- median images per identity: **1**
- singleton identities in train: **310/587 = 52.8%**

Source: `reports/assets/dataset_train_identity_stats.csv`

In best run (`b300`):

- Salamander test images: 689
- Predicted clusters: 562
- Singletons: 490 (71.1%)
- Validation ARI: 0.3888

Across strong runs, Salamander singletons remain high:

![Salamander Fragmentation](assets/figures/fig02_salamander_singletons_vs_ari.png)

### 6.2 Interpretation

- This is **not only** a disconnected-graph issue.
- In best runs, Salamander graph components are often near-connected (`1` or `3` components, largest component `687+` nodes).
- Core issue is conservative merge behavior (high precision, lower recall) under difficult/long-tail identity structure.
- Very low `k` is clearly harmful (`b050-k050-mutual`: 265 components, ARI drop to 0.2930).

### 6.3 Is there anything wrong in `src/`?

Current assessment:

- No obvious correctness bug in wildlife-tools/Kornia integration paths.
- The behavior looks like a modeling/operating-point issue, not a crash bug.

## 7. Second-Place Submission Snapshot

Submitted file:

- `experiments/kaggle-submission-best-b300/submission.csv`
- SHA256: `b516d7b6b6c5c79941412eea7bc1a9c7aebfb0a983c3b7e540cab50c2637d056`

Config used:

- `experiments/kaggle-submission-best-b300/config.yaml`
- Core params: `k=300`, `b=300`, `mutual_knn=true`, 5 local channels, `powell_linear`

Kaggle status (queried 2026-02-23):

- Submission timestamp (Kaggle listing): `2026-02-23 03:30:37`
- Public score: **`0.34466`**
- Public leaderboard position: **2nd**

![Kaggle Snapshot](assets/figures/fig06_kaggle_leaderboard_snapshot.png)

## 8. Recommended Next Steps

1. Submit `b100-k200-mutual` next. It is the #2 local run and may generalize differently on public LB.
2. Add a Salamander anti-fragmentation objective term (penalize extreme singleton ratio during tuning).
3. Expand diagnostics with explicit connected-component stats in `diagnostics.json` for every dataset split.
4. Re-run incomplete `k=all` settings with a longer walltime budget to close the `006` matrix.
5. Evaluate a two-policy fusion setup (e.g., SeaTurtle equal-average fallback, weighted elsewhere).

## 9. Reproducibility

Regenerate all report assets:

```bash
python reports/generate_team_report_assets.py
```

File locations:

- Report: `reports/team_update_2026-02-23.md`
- Figures: `reports/assets/figures/`
- Tables: `reports/assets/*.csv`

## 10. References

- AnimalCLEF 2025 first-place paper (`paper_251`): https://ceur-ws.org/Vol-4038/paper_251.pdf
- Webmaking 2025 paper (`paper_253`): https://ceur-ws.org/Vol-4038/paper_253.pdf
- WildFusion paper: https://arxiv.org/abs/2408.12934
- wildlife-tools docs root: https://wildlifedatasets.github.io/wildlife-tools/
- wildlife-tools WildFusion implementation: https://raw.githubusercontent.com/WildlifeDatasets/wildlife-tools/main/wildlife_tools/similarity/wildfusion.py
- wildlife-tools LightGlue matcher implementation: https://raw.githubusercontent.com/WildlifeDatasets/wildlife-tools/main/wildlife_tools/similarity/pairwise/lightglue.py
- Kornia feature docs: https://kornia.readthedocs.io/en/latest/feature.html
- AnimalCLEF 2026 Kaggle: https://www.kaggle.com/competitions/animal-clef-2026
