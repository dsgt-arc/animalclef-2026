# Concept: Conformal Prediction for Open-Set Re-ID

**Status**: nascent
**Created**: 2025-12-24
**Updated**: 2025-12-24

## Idea

Conformal prediction (CP) can provide **statistically valid prediction sets** for animal re-identification, with a remarkable connection to the **Good-Turing estimator** from species sampling theory. The key insight: detecting whether a query image belongs to a *novel individual* (not in database) is mathematically equivalent to estimating the probability of observing a *new species*—a problem Turing solved in WWII. Recent work (Oct 2025) adapts this for open-set classification, providing the missing piece for BAUS optimization.

The Good-Turing estimator says: **the probability of seeing a new species ≈ (count of species seen exactly once) / (total observations)**. This translates directly to: "if many database individuals appear only once, expect more unknowns."

## Motivation

**Why this matters for AnimalCLEF:**

The BAUS metric measures accuracy on **unknown samples**—individuals not in the database. Current approaches:
- Threshold on similarity score (arbitrary, not calibrated)
- Learn a binary classifier (needs labeled unknowns for training)

**Conformal prediction offers:**
1. **Valid coverage guarantee**: "The true match is in our prediction set with probability ≥ 90%"
2. **Principled unknown detection**: If prediction set is empty or contains only "joker" (⊛), predict unknown
3. **No distribution assumptions**: Works with any black-box similarity model
4. **Good-Turing connection**: Leverages decades of species sampling theory

**The species sampling parallel:**
```
Ecology Problem              →  Animal Re-ID Problem
─────────────────────────────────────────────────────
Species in population        →  Individuals in database
Observed species             →  Individuals with matches
Unseen species               →  Novel individuals (unknown)
Singleton species (n=1)      →  Individuals with 1 image
Good-Turing estimate         →  Probability query is unknown
```

## Background

### Good-Turing Frequency Estimation

Developed by Alan Turing and I.J. Good at Bletchley Park for cryptanalysis, later applied to:
- Linguistics (unseen words)
- Ecology (species richness)
- Genomics (unseen variants)

**Core formula**: Probability of observing a new species ≈ N₁/N

Where:
- N₁ = number of species observed exactly once ("singletons")
- N = total number of observations

**Intuition**: If many species appear only once, there are likely many more unseen species.

### Conformal Prediction Basics

CP constructs prediction sets with finite-sample coverage guarantee:

```python
# Standard conformal prediction
def conformal_predict(query, calibration_set, alpha=0.1):
    # 1. Compute nonconformity scores on calibration set
    scores = [nonconformity(x, y) for x, y in calibration_set]

    # 2. Find threshold at (1-alpha) quantile
    threshold = quantile(scores, 1 - alpha)

    # 3. Return all labels with score ≤ threshold
    return {y for y in labels if nonconformity(query, y) <= threshold}

# Guarantee: P(true_label ∈ prediction_set) ≥ 1 - α
```

### The Open-Set Problem

Standard CP assumes closed label set. In open-set:
- Test samples may have labels never seen in training
- Standard CP under-covers by exactly P(new label)

**Solution**: Conformal Good-Turing p-values.

### Conformal Good-Turing (Oct 2025)

From "Conformal Inference for Open-Set and Imbalanced Classification":

**Prediction set structure:**
```
{seen labels}           — if confident it's a known individual
{⊛}                     — if confident it's unknown (joker only)
{seen labels} ∪ {⊛}     — if uncertain
```

**Good-Turing conformal p-value for novel class (k=0):**

```
ψ₀^GT = (1 + Σᵢ∈S₁ 𝕀[ŝ₀(Xₙ₊₁) ≥ ŝ₀(Xᵢ)]) / (n+1)
```

Where:
- S₁ = indices of observations with singleton labels (appear exactly once)
- ŝ₀ = outlier score (e.g., Local Outlier Factor on features)
- The test compares query's outlierness to singleton observations

**Intuition**: Compare the query to the "rarest" known individuals. If it's more of an outlier than they are, it's likely unknown.

## Open Questions

- How does Good-Turing perform when database has many images per individual (few singletons)?
- Can we use embedding distance rather than LOF for outlier scoring?
- How to allocate error budget α between "wrong known" vs "missed unknown"?
- Does the exchangeability assumption hold across species (lynx vs turtle)?
- Can we combine Good-Turing p-values with similarity-based p-values?

## Testable Hypotheses

1. **Singleton ratio predicts BAUS difficulty**: Datasets with more singleton individuals (one image each) will have higher unknown rates and benefit more from Good-Turing approach

2. **Good-Turing outperforms threshold**: Conformal Good-Turing detection of unknowns will achieve better BAUS than fixed similarity threshold, especially when unknown rate varies

3. **Coverage holds empirically**: Despite potential exchangeability violations, conformal sets will achieve ≥85% coverage (vs nominal 90%) on held-out data

4. **Feature-based scoring improves over label-only**: Using embedding-based outlier detection (LOF, isolation forest) provides better novel detection than pure Good-Turing counting

5. **Error budget matters for BAKS/BAUS tradeoff**: Allocating more α to αunseen improves BAUS at cost of BAKS; optimal allocation depends on unknown rate

## Connections

- **Based on**:
  - [Conformal Inference for Open-Set Classification](https://arxiv.org/abs/2510.13037)
  - [Good-Turing Frequency Estimation](https://en.wikipedia.org/wiki/Good%E2%80%93Turing_frequency_estimation)
  - [docs/concepts/calibration-and-uncertainty-quantification.md](calibration-and-uncertainty-quantification.md)
- **Related to**:
  - [docs/concepts/baks-baus-evaluation-metrics.md](baks-baus-evaluation-metrics.md)
  - [docs/concepts/local-feature-matching-for-wildlife.md](local-feature-matching-for-wildlife.md)
- **Could lead to**: Experiments on Good-Turing for unknown detection, comparison with threshold-based methods

## Notes

### The Good-Turing Formula Family

For label frequency k, the probability that the *next* observation has a label seen exactly k times:

```
P(next has freq-k label) ≈ (k+1) × M_{k+1} / N
```

Where M_k = number of distinct labels appearing exactly k times.

**Special cases:**
- k=0 (new species): P ≈ M₁/N (singleton fraction)
- k=1 (doubling a singleton): P ≈ 2×M₂/N

### Algorithm Sketch for Animal Re-ID

```python
import numpy as np
from sklearn.neighbors import LocalOutlierFactor

class ConformalGoodTuringReID:
    def __init__(self, alpha=0.1, alpha_unseen_ratio=0.5):
        self.alpha = alpha
        self.alpha_unseen = alpha * alpha_unseen_ratio
        self.alpha_seen = alpha * (1 - alpha_unseen_ratio)

    def fit(self, embeddings, labels):
        """
        embeddings: (N, D) array of database embeddings
        labels: (N,) array of individual IDs
        """
        self.embeddings = embeddings
        self.labels = labels

        # Count label frequencies
        unique, counts = np.unique(labels, return_counts=True)
        self.label_counts = dict(zip(unique, counts))

        # Identify singletons (individuals with exactly 1 image)
        self.singletons = [i for i, l in enumerate(labels)
                          if self.label_counts[l] == 1]

        # Fit outlier detector on all embeddings
        self.lof = LocalOutlierFactor(novelty=True)
        self.lof.fit(embeddings)

        # Compute outlier scores for singletons (for comparison)
        self.singleton_scores = -self.lof.decision_function(
            embeddings[self.singletons]
        )

    def predict(self, query_embedding):
        """
        Returns: (prediction_set, is_unknown_flag)
        """
        # 1. Compute query's outlier score
        query_score = -self.lof.decision_function(query_embedding.reshape(1, -1))[0]

        # 2. Good-Turing p-value for "unknown"
        # Count how many singletons are MORE outlying than query
        n_more_outlying = np.sum(self.singleton_scores >= query_score)
        p_unknown = (1 + n_more_outlying) / (len(self.singletons) + 1)

        # 3. Compute similarities to all database images
        similarities = cosine_similarity(query_embedding, self.embeddings)

        # 4. Standard conformal for known labels
        # (simplified: use similarity threshold)
        pred_set = self._conformal_prediction_set(similarities)

        # 5. Decision logic
        if p_unknown < self.alpha_unseen:
            # Strong evidence for unknown
            return set(), True
        elif len(pred_set) == 0:
            # No good matches → unknown
            return set(), True
        else:
            # Return prediction set (may include joker if uncertain)
            include_joker = p_unknown < 0.5  # Could be unknown
            return pred_set, include_joker
```

### Missing Mass Interpretation

The **missing mass** is the total probability of all unseen classes:

```
Missing Mass = P(next observation is from unseen class)
             ≈ M₁/N  (Good-Turing estimate)
```

For re-ID:
- If database has 100 individuals, 30 seen only once (singletons)
- Missing mass ≈ 30/100 = 30%
- Expect ~30% of queries to be unknown individuals

This gives a **prior** on unknown rate without any labeled unknown examples!

### Comparison with Current Methods

| Aspect | Threshold-Based | Good-Turing Conformal |
|--------|----------------|----------------------|
| Requires | Tuned threshold | Only database + α |
| Adapts to | Nothing (fixed) | Database composition |
| Unknown rate prior | None | Estimated from singletons |
| Guarantee | None | Coverage (if exchangeable) |
| Handles imbalance | Poorly | Explicitly via weighting |

### Practical Considerations

**When Good-Turing helps most:**
- Many singletons in database (sparse observations)
- Unknown rate varies across deployments
- Need principled uncertainty without labeled unknowns

**When it may struggle:**
- Very dense database (many images per individual, few singletons)
- Severe distribution shift between database and queries
- Need to tune for specific BAKS/BAUS tradeoff

### Implementation Resources

```python
# Libraries
pip install mapie      # Conformal prediction
pip install crepes     # Conformal regressors/predictors
pip install nonconformist  # Classic CP implementation

# The open-set paper's code
# https://github.com/[authors]/conformal-openset  # Check paper for link
```

### Key Papers

```bibtex
@article{xie2025conformal,
  title={Conformal Inference for Open-Set and Imbalanced Classification},
  author={Xie, Tianmin and Liang, Ziyi and Favaro, Stefano and Sesia, Matteo},
  journal={arXiv preprint arXiv:2510.13037},
  year={2025}
}

@article{good1953population,
  title={The population frequencies of species and the estimation of
         population parameters},
  author={Good, Irving John},
  journal={Biometrika},
  volume={40},
  pages={237--264},
  year={1953}
}

@article{orlitsky2003always,
  title={Always Good Turing: Asymptotically optimal probability estimation},
  author={Orlitsky, Alon and Santhanam, Narayana Prasad and Zhang, Junan},
  journal={Science},
  volume={302},
  pages={427--431},
  year={2003}
}
```

### The Turing Connection

Alan Turing developed this at Bletchley Park for a practical problem: estimating how many unseen German message types existed based on observed frequencies. The same math applies to:

- How many animal species are in an ecosystem?
- How many words exist in a language?
- **How many individuals might query that aren't in our database?**

There's something poetic about using WWII cryptanalysis to identify individual animals.
