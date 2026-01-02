---
type: paper
source: https://arxiv.org/abs/2408.12934
captured: 2026-01-02
tags:
  - wildlife
  - re-identification
  - image-retrieval
  - score-calibration
  - ensembling
  - local-feature-matching
  - megadescriptor
  - dinov2
---

# WildFusion: Individual Animal Identification with Calibrated Similarity Fusion

## Source
- Paper (arXiv): https://arxiv.org/abs/2408.12934
- HTML (easy to skim): https://arxiv.org/html/2408.12934v1
- Reference implementation: https://github.com/WildlifeDatasets/wildlife-tools
- Implementation docs (WildFusion module + examples): https://wildlifedatasets.github.io/wildlife-tools/wildfusion/

## Summary
WildFusion is a *score-level* ensemble for animal re-identification that makes **local feature matching** scores and **global deep embedding** similarities comparable by calibrating each score into a probability-like value in [0, 1], then fusing them (typically by averaging). The key practical impact is that it can deliver strong identification accuracy **without fine-tuning**, and even supports a “local-only” *zero-shot* mode where you rely solely on local matchers plus a generic calibration.

## Key Points
- **Calibrate before fusing heterogeneous similarities.** Local match counts (0…∞) and cosine similarities (≈[-1, 1]) are not directly compatible; WildFusion calibrates each model’s similarity score into a probability that a pair matches, then fuses calibrated scores.
- **Use isotonic calibration + monotonic interpolation when ties matter.** The paper highlights that “standard” isotonic can create flat regions (ties), which is problematic for ranking; they use isotonic regression and then monotonic interpolation (PCHIP) to obtain a *strictly increasing* calibration function.
- **Local matching alone can be competitive.** In the reported 17-dataset benchmark, the “local-only” WildFusion variant can outperform the MegaDescriptor global model on many datasets, suggesting strong transfer from modern matchers like LoFTR / LightGlue.
- **A robust default for the local-match confidence threshold exists.** For the match-confidence threshold (the cutoff for counting a match), values roughly in **[0.4, 0.6]** work well across methods; using a fixed value around **0.45** can beat dataset-specific tuning in their study.
- **Calibration is data-efficient; scaling can be handled via shortlists.** Their ablations suggest calibration can work with very few labeled images (order of ~10) and performance saturates after a few hundred; for speed, a shortlist strategy uses cheap global scores to limit expensive local matching computations.

## Relevant Sections

### Problem setting: closed-set retrieval
- They treat re-identification as **image retrieval**: each query image is matched against a database; the predicted identity is the identity of the top-ranked database image.
- Metric: **top-1 accuracy** on closed-set splits.

### Local similarity score definition (match counting)
- Local similarity is based on **counting significant matches** whose confidence exceeds a threshold (hyperparameter). This makes the local score sensitive to the threshold choice, but the paper’s ablation shows wide robustness.
- Practical interpretation:
  - low threshold → many matches, including background/low-quality matches
  - high threshold → very few matches, risk of near-zero scores for most pairs

### Score calibration (why + how)
- WildFusion calibrates similarity scores so their magnitude becomes meaningful across models: calibrated scores are intended to correspond to the **probability** that two images depict the same individual.
- Calibration methods discussed:
  - **Platt scaling** (logistic regression on the raw score)
  - **Isotonic regression**, then **PCHIP interpolation** to enforce strict monotonicity for ranking.

### Fusion rule (WildFusion score)
- After calibration, the fusion is a **weighted average** of calibrated scores (equal weights are used when score variances are assumed similar).
- This is a simple but effective ensemble assumption: treat calibrated outputs as independent noisy measurements of the same latent “match probability.”

### Empirical results (useful headline numbers)
- Reported average top-1 accuracy over 17 datasets:
  - MegaDescriptor-L-384 alone: **75.50%**
  - WildFusion (local-only): **78.48%**
  - WildFusion (local + global): **83.99%**
- Biggest gains appear on several challenging datasets (e.g., NDD20 shows a large jump when adding local scores).

### Ablations that translate into “defaults”
- **Local match threshold:** values in **[0.4, 0.6]** work well across datasets; fixed **0.45** is a reasonable cross-dataset default.
- **Score selection:** combining a fine-tuned global model (MegaDescriptor-L) with at least one strong local matcher yields large improvements; using DINOv2 as the global score helps less than a re-id-tuned global model.
- **Calibration choice:** isotonic regression can be marginally better on average, but logistic can outperform it on some datasets → calibration quality is dataset-dependent.
- **Low-data calibration:** calibration is described as data-efficient; with a fixed threshold, calibrating with only **~10 labeled images** can still yield reasonable average performance (and gains saturate after on the order of **~200** images).

### Scaling to large databases: shortlist strategy
- They propose a practical compute strategy:
  1) compute a *cheap* global similarity (e.g., MegaDescriptor/DINOv2 cosine)
  2) select a top-K shortlist
  3) compute *expensive* local / WildFusion scores only on the shortlist, then rerank
- In their example, needing ~200 expensive evaluations per query on a dataset with a 6k-image database implies **>30×** speed-up vs exhaustive local matching, with little or no accuracy loss.

### Zero-shot mode (no target-dataset calibration)
- They test “zero-shot” by training calibration on a different subset/dataset and evaluating on the target.
- In this setting they use **local matching scores only** (to avoid using a global model trained on the evaluated data) and report an average accuracy of **76.2%**, only ~2.3pp below dataset-specific calibration.

### Limitations noted by the authors
- Local matchers (LoFTR/LightGlue) are trained mostly on **static-object** datasets; animal pose/occlusion can break matching.
- The method is currently best for **offline analysis**; even with shortlist strategies, full real-time identification at large scale is still challenging.

## Connections
- **Informs concepts**
  - *Calibration as a unifying interface*: converting heterogeneous similarity functions into calibrated probabilities so you can ensemble them cleanly.
  - *Hybrid retrieval pipelines*: “global for recall, local for precision,” with explicit compute budgets.
  - *Low-label adaptation*: small calibration sets as a lightweight alternative to fine-tuning.

- **Potential experiments (actionable)**
  1) **Swap calibration methods**: compare isotonic+PCHIP vs. Platt scaling vs. Beta calibration / temperature scaling / monotonic splines; measure both accuracy and ranking stability (ties).
  2) **Learn fusion weights**: instead of equal weights, estimate per-score noise/variance on a small dev set and set weights accordingly; test if this reduces dataset-to-dataset variance.
  3) **Active calibration data selection**: choose which pairs to label for calibration (uncertainty sampling on score distributions) to minimize labeling burden.
  4) **Open-set re-id**: add a reject option (“new individual”) using calibrated fused scores; evaluate trade-offs vs closed-set.
  5) **Domain-adapt local matchers**: fine-tune or retrain LightGlue/LoFTR-style matchers on animal imagery (pose + occlusion augmentations) and measure improvements.
  6) **Budget/latency curves**: reproduce the shortlist experiment and sweep compute budget B/top-K to get an accuracy–latency Pareto curve per species.

- **Implementation notes (quick start)**
  - Use the `wildlife-tools` WildFusion module as a baseline implementation.
  - Minimal practical pipeline:
    1) pick 1–N local matchers (e.g., LightGlue+{SuperPoint, ALIKED, DISK}, plus/or LoFTR)
    2) pick a global descriptor (MegaDescriptor-L recommended when available)
    3) create calibration pairs from a small labeled set (positive/negative pairs)
    4) fit per-score calibration models (start with isotonic)
    5) fuse calibrated scores (simple average)
    6) for large DBs, run global → shortlist → WildFusion rerank

## Citation
```bibtex
@article{cermak2024wildfusion,
  title={WildFusion: Individual animal identification with calibrated similarity fusion},
  author={Cermak, Vojt{\v{e}}ch and Picek, Lukas and Adam, Luk{\'{a}}{\v{s}} and Neumann, Luk{\'{a}}{\v{s}} and Matas, Ji{\v{r}}{\'{\i}}},
  journal={arXiv preprint arXiv:2408.12934},
  year={2024}
}
```
