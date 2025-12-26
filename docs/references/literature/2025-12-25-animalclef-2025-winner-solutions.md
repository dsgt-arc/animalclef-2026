# Reference: AnimalCLEF 2025 Winner Solutions and Top Team Approaches

**Source**: https://ceur-ws.org/Vol-4038/
**Date Captured**: 2025-12-25
**Type**: paper

## Summary

Collection of insights from AnimalCLEF 2025 CEUR-WS working notes proceedings. The competition attracted 270 participants across 230 teams, with 136 outperforming the MegaDescriptor baseline. Top solutions consistently used global-local fusion approaches with calibration, achieving up to 67.42% on the private leaderboard.

## Key Points

- **WildFusion dominates**: Global (MegaDescriptor) + Local (LightGlue) fusion with calibration provided +21pp over baseline
- **Dual-backbone ArcFace**: Combining MegaDescriptor-L-384 + MIEW-msv3 into 3688-dim vector with ArcFace head was effective
- **Hidden test structure**: 31% public / 69% private split; salamanders had most singletons making them hardest for BAUS
- **Triplet learning findings**: Post-hoc metric learning effectiveness depends heavily on backbone quality; helped MegaDescriptor (+0.13) but not DINOv2 (+0.03)
- **XGBoost for final stage**: Added +2.4pp on top of embedding-based approaches

## Relevant Sections

### Competition Structure

- **Test species**: Loggerhead sea turtles, fire salamanders, Eurasian lynxes
- **SalamanderID2025 subset**: 1388 training images, 689 query images, 587 unique individuals (~2.4 images/individual average)
- **Challenge**: "Pronounced long-tail imbalance" with salamanders having mostly single-image observations
- **Metrics**: BAKS (known) + BAUS (unknown) with geometric mean for final score

### Top Team Rankings and Approaches

| Rank | Team | Private Score | Paper |
|------|------|---------------|-------|
| 2nd | Webmaking (Nelly Semenova) | 67.42% | paper_253.pdf |
| - | HSE University | - | paper_251.pdf |
| - | Korean Team | - | paper_245.pdf |
| - | DS@GT | - | paper_250.pdf |

### Webmaking Solution (2nd Place, 67.42%)

**Paper**: "Meta-Algorithm for Open-Set Animal Re-ID: WildFusion, XGBoost, and Dual-Backbone ArcFace"

Key components:
1. **Dual-stream backbone**: MegaDescriptor-L-384 (global textures) + MIEW-msv3 (fine pointwise details)
2. **Joint embedding**: Both outputs after BatchNorm concatenated into 3688-dimensional vector
3. **ArcFace head**: Maximizes inter-class angular margins, effective for small-sample conditions
4. **WildFusion calibration**: Isotonic regression to calibrate similarity scores before fusion
5. **XGBoost classifier**: Final stage classification on fused features

Ablation results (cumulative):
- WildFusion over MegaDescriptor baseline: +21pp
- Adding XGBoost: +2.4pp
- Dual-backbone ArcFace stage: +3pp

### DS@GT Solution

**Paper**: "Triplet Learning over ViT Manifolds with Nearest Neighbor Classification for Animal Re-identification"
**Authors**: Anthony Miyaguchi, Chandrasekaran Maruthaiyannan, Charles R. Clark
**Code**: https://github.com/dsgt-arc/animalclef-2025

Approach:
- Pre-trained self-supervised ViT embeddings
- K-NN classifier with statistical thresholding
- Triplet learning projection head for manifold refinement

Key finding: Triplet learning effectiveness is contingent on backbone quality:
- MegaDescriptor + triplet: +0.13 improvement
- DINOv2 + triplet: +0.03 improvement (minimal)

Limitations noted: Need larger individual dataset and careful hyperparameter tuning.

### HSE University Solution

**Paper**: "Individual Wildlife Recognition via Hybrid Global-Local Matching and Segmentation-Aware Filtering"
**Authors**: Roman Pakhomov, Grigory Demidov, et al.

Approach highlights:
- Hybrid global-local matching
- Segmentation-aware filtering to focus on animal regions

### Korean Team Solution

**Paper**: "Fusion of Global and Local Descriptors with Feature Calibration for Multi-Species Animal Re-Identification"
**Authors**: Dongyeon Kim, Bohee Park, et al.

Approach: Global-local fusion with feature calibration (similar theme to other top solutions).

### Original WildFusion Method

**Paper**: https://arxiv.org/abs/2408.12934

Core idea: Fuse deep scores (MegaDescriptor/DINOv2) with local matching similarity (LoFTR/LightGlue) using calibrated similarity scores.

Results on benchmark:
- With fusion: 84.0% mean accuracy
- Without fusion: 75.5% (global only)
- Improvement: +8.5pp, 35% reduction in relative error

## Connections

- **Related concepts**:
  - [docs/concepts/calibration-and-uncertainty-quantification.md](../concepts/calibration-and-uncertainty-quantification.md) - WildFusion calibration approach
  - [docs/concepts/local-feature-matching-for-wildlife.md](../concepts/local-feature-matching-for-wildlife.md) - LightGlue/SuperPoint usage
  - [docs/concepts/baks-baus-evaluation-metrics.md](../concepts/baks-baus-evaluation-metrics.md) - Evaluation metrics
- **Informs experiments**: Local CV strategy should weight salamander performance heavily due to singleton prevalence

## Raw Notes

### Implications for Local CV (2026)

1. **Singleton handling critical**: Salamanders had ~2.4 images/individual, making BAUS difficult
2. **Species weighting**: Consider weighting CV by singleton ratio:
   - Salamander: highest weight (most singletons)
   - Turtle: medium
   - Lynx: lower

3. **What top solutions did NOT use**:
   - 3D canonical models (all used 2D approaches)
   - Complex pose normalization
   - Species-specific models (all used multi-species approaches)

4. **Consistent patterns across top teams**:
   - Global + local fusion
   - Calibration before fusion
   - MegaDescriptor as primary backbone
   - Additional classifiers (XGBoost, KNN) on embeddings

### Papers to Read in Detail

- paper_253.pdf (Webmaking/WildFusion) - highest performing with public score
- paper_250.pdf (DS@GT) - our team's approach for comparison
- paper_231.pdf (Overview) - full competition analysis
