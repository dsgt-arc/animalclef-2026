# Reference: MiewID-msv3 Model Card

**Source**:
- https://huggingface.co/conservationxlabs/miewid-msv3
- https://arxiv.org/abs/2412.05602
**Date Captured**: 2026-03-15
**Type**: documentation
**Why It Matters Here**: MiewID is the current best-reviewed Lynx backbone in this workspace and the official host baseline choice for Lynx-like datasets.

## Summary

The MiewID-msv3 model card describes a wildlife re-identification feature extractor trained on data spanning `64` wildlife species, while the underlying multispecies Miew paper reports a closely related training recipe on `49` species, `37k` individuals, and `225k` images using an EfficientNetV2 backbone with sub-center ArcFace and dynamic margins. For this workspace, the key value is that Miew is already a species-aware animal re-identification embedding model with strong zero-shot transfer, not a generic vision encoder that still needs metric-learning from scratch.

## Key Takeaways

- MiewID-msv3 is a multi-species wildlife re-identification backbone, not a generic visual encoder.
- The released model is relatively lightweight for its use case at `51.11M` parameters and `440 x 440` input size.
- The model card reports Eurasian lynx results (`mAP=57.7`, `rank-1=69.8`) on `Whiskerbook.org`, which is a direct species-match prior.
- The training mix spans `64` wildlife species, which makes it a stronger prior for Lynx transfer than generic SSL alone.
- The Miew paper reports strong zero-shot behavior and says the multispecies model beat MegaDescriptor on unseen species by an average `19.2%` top-1 across `33` tested species.
- Because the underlying recipe already uses ArcFace-style metric learning, adding a fresh ArcFace head is most justified when doing true species-specific fine-tuning, not when merely trying to make the base embedding metric-aware.

## Evidence Or Claims Worth Testing

- MiewID should remain the first backbone to extend for Lynx local matching, masked views, and shortlist tuning.
- If a new backbone is tested, MiewID should be the control rather than MegaDescriptor for Lynx-specific comparisons.
- MiewID plus a complementary second channel may outperform MiewID alone, but that should be treated as a fusion question, not evidence that MiewID is the wrong primary anchor.
- If fine-tuning is attempted, adapting Miew to Lynx-specific data is a more evidence-based first move than replacing it with a generic SSL backbone.

## Connections

- Related experiments: [experiments/01-baseline/002-baseline-miew](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/002-baseline-miew), [experiments/05-local-matching/002-lynx-miew-cropblack-local-bakeoff](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/002-lynx-miew-cropblack-local-bakeoff)
- Related working-knowledge entries: [docs/concepts/working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md)

## Action For This Workspace

- Default to adopt / test / ignore: adopt as the Lynx backbone control.
- Concrete follow-up: keep MiewID as the Lynx anchor while testing preprocessing, local channels, shortlist size, and later dual-backbone fusion.

## Confidence And Limits

- Confidence: high
- Main limitation: the model card reports identification metrics, not ARI-driven clustering results on AnimalCLEF.

## Raw Notes

- The model card reports Eurasian lynx as `eurasianlynx 57.7 69.8 79.3 84.2 88.7`.
- The repo uses `conservationxlabs/miewid-msv3` as the configured Lynx default.
- The paper frames Miew as a multispecies embedding trained with sub-center ArcFace and dynamic margins, so a future "ArcFace experiment" should be understood as additional species-specific adaptation on top of an already ArcFace-like prior.
