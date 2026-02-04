# Concept: Fine-tuning DINOv3 for Wildlife Re-Identification (MegaDescriptor-style)

**Status**: developing
**Created**: 2026-01-23
**Updated**: 2026-01-23

## Idea

Fine-tune a DINOv3 backbone (ViT or ConvNeXt) with a MegaDescriptor-like supervised metric learning recipe (ArcFace, multi-dataset training) to create a general-purpose wildlife re-identification descriptor. Evaluate the resulting embeddings with cosine similarity and 1-NN retrieval under the WildlifeDatasets protocol.

## Motivation

MegaDescriptor shows that supervised, multi-dataset training yields strong wildlife re-ID performance. DINOv3 provides stronger generic features than earlier backbones, so a MegaDescriptor-style fine-tuning recipe may deliver a competitive or superior descriptor while keeping a simpler ViT-based architecture.

## Success Criteria

- Primary: improve median top-1 accuracy across the dataset suite under the standard 80/20 closed-set protocol (cosine similarity + 1-NN).
- Secondary: measurable improvements on hard datasets (occlusion, low resolution, viewpoint variation) and stable generalization to held-out species.

## Background

Relevant internal references:

- `docs/references/literature/2025-12-24-wildlife-datasets-toolkit.md` (MegaDescriptor, WildlifeDatasets protocol, training recipe)
- `docs/references/literature/2026-01-02-wildfusion-calibrated-similarity-fusion.md` (global descriptor context)

Key external sources to capture as references:

- DINOv3 model card (pooling guidance, patch size 16, fine-tuning cautions, gated checkpoints)
- MegaDescriptor-L-384 model card (Swin-L, 384x384, multi-dataset training)
- WildlifeDatasets WACV 2024 paper (protocol, ArcFace recipe, hyperparameter grid)
- Swin-L model card (windowed attention and scaling tradeoffs)

## Guardrails

- Keep the evaluation protocol fixed early: 80/20 closed-set split, cosine similarity + 1-NN.
- Always report per-dataset top-1 and median with IQR to match the WildlifeDatasets framing.
- Prefix identities with dataset names to avoid collisions when merging datasets.
- Confirm closed-set constraints and track near-duplicate leakage across bursts or camera trap sequences.
- Use deterministic preprocessing and prefer animal-region crops (bbox/segmentation) where available.
- DINOv3 ViTs use patch size 16; resize to multiples of 16 (384x384 recommended) to avoid silent cropping.
- Treat pooling as a first-class method choice; track token sources and reductions.
- Fine-tuning can increase bias; include held-out dataset checks before declaring success.
- Account for gated DINOv3 checkpoints in reproducibility workflows.
- Disambiguate WildFusion papers (2408.12934 for animal ID vs 2409.19904 robotics).

## Open Questions

- Which DINOv3 backbone size (ViT-B/16 vs larger) offers the best tradeoff for 384x384 training?
- Which pooling strategy yields the most stable re-ID performance (class token vs class+patch vs learned pooling)?
- How many datasets can be mixed before compute becomes prohibitive, and does dataset-balanced sampling help?
- How sensitive is performance to bbox crops versus full frames for fine-grained markings?
- Does partial fine-tuning improve results without eroding cross-species generalization?

## Testable Hypotheses

1. ArcFace head-only training on multi-dataset data improves median top-1 over frozen DINOv3 embeddings.
2. Partial fine-tuning (last blocks) adds gains beyond head-only training without harming held-out datasets.
3. Fine-tuned DINOv3 can match or exceed MegaDescriptor-L-384 on median top-1 under the same protocol.
4. Pooling choice is material; the best pooling outperforms auto pooling by at least 1 pp.

## Connections

- **Based on**: `docs/references/literature/2025-12-24-wildlife-datasets-toolkit.md`
- **Related to**: `docs/concepts/local-feature-matching-for-wildlife.md`, `docs/concepts/calibration-and-uncertainty-quantification.md`
- **Could lead to**: experiment proposal for multi-dataset DINOv3 fine-tuning and evaluation

## Notes

### Phased Plan (MegaDescriptor-style)

1. Lock the baseline protocol: 80/20 closed-set split, cosine similarity, 1-NN evaluation.
2. Build a dataset mixture manifest with unique identity prefixes and deterministic preprocessing.
3. Implement an evaluation harness that outputs per-dataset top-1 and aggregate medians.
4. Run frozen DINOv3 baselines with pooling ablations (class, class+mean patch, pooler_output).
5. Train an ArcFace head with the backbone frozen (SGD, momentum 0.9, 100 epochs, cosine LR, batch 128).
6. Partially unfreeze the last blocks with discriminative learning rates (head 1e-3, backbone 1e-4).
7. Mini-sweep ArcFace hyperparameters if needed (lr {0.01, 0.001}, margin {0.25, 0.5, 0.75}, scale {32, 64, 128}).
8. Compare against MegaDescriptor-L-384 under identical preprocessing and splits.
9. Extend to robustness checks (open-set, time-aware splits, leave-one-dataset-out).

### Pooling Ablation Checklist

- pooler_output embedding
- class token only
- class token + mean patch tokens + linear projection
- optional attention pooling over patch tokens

### Architecture and Compute Tradeoffs

- Swin uses windowed attention and scales roughly linearly with image size; global-attention ViTs scale quadratically.
- Patch size 16 can be coarse for fine-grained markings; higher resolution or pooling choices may be required.

### Operational Deliverables

- A single inference function: preprocess -> forward -> pooling -> L2 normalize.
- Reference embedding cache builder and cosine 1-NN retrieval API.
- Documented evaluation harness and manifest for reproducibility.

### External References to Capture

- DINOv3 model card: https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m
- MegaDescriptor-L-384 model card: https://huggingface.co/BVRA/MegaDescriptor-L-384
- WildlifeDatasets WACV 2024 paper: https://openaccess.thecvf.com/content/WACV2024/papers/Cermak_WildlifeDatasets_An_Open-Source_Toolkit_for_Animal_Re-Identification_WACV_2024_paper.pdf
- Swin-L model card: https://huggingface.co/microsoft/swin-large-patch4-window12-384
