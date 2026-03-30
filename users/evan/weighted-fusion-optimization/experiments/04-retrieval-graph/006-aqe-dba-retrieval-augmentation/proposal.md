# Proposal: 006-aqe-dba-retrieval-augmentation

**Status**: proposed
**Created**: 2026-03-12
**Author**: evan

## Hypothesis

Applying average query expansion (AQE) and database-side augmentation (DBA) before retrieval-graph construction will improve neighborhood quality enough to raise downstream ARI, especially for datasets where raw global similarity is too brittle.

## Background

`001` showed that graph density changes alone did not improve labeled validation quality, and `003`/`004` focus on unsupervised reranking after similarity is already computed. AQE and DBA are complementary retrieval-side augmentations: they alter the descriptor space itself before graph construction rather than only reweighting neighbors after ranking.

This makes them a good next experiment if reranking helps only modestly or if Salamander remains too fragmented under raw global descriptors.

Reference motivation:

- Arandjelovic and Zisserman, "Three things everyone should know to improve object retrieval", CVPR 2012

## Method

### Approach

Compare the current raw descriptor control against AQE-only, DBA-only, and combined AQE+DBA variants while keeping the same retrieval graph and clustering backend.

### Setup

| Component | Details |
|-----------|---------|
| Data | `LynxID2025`, `SalamanderID2025`, `SeaTurtleID2022`, `TexasHornedLizards`; grouped CV with nested tuning |
| Compute | 1 GPU SLURM array job with 4 tasks after descriptor-augmentation support exists |
| Code insertion point | augment global descriptors after embedding extraction and before similarity-matrix construction |
| Planned configs | `configs/raw-augmentation-control.yaml`, `configs/aqe-top10-alpha3-r1.yaml`, `configs/dba-top10-alpha3-r1.yaml`, `configs/aqe-dba-top10-alpha3-r1.yaml` |

### Procedure

1. Start from the `001` carry-forward graph control: `k=20`, `b=20`, `mutual_knn=true`.
2. Keep preprocessing, global backbone, local matching, calibration, fusion, and clustering backend fixed.
3. Add descriptor augmentation support using a nested `retrieval.augmentation` config block.
4. Compare raw descriptors against AQE-only, DBA-only, and combined AQE+DBA.
5. If combined augmentation helps, optionally follow up with a second sweep on `top_m` or `rounds`.

### Variables

- **Independent**: descriptor augmentation method and parameters
- **Dependent**: `ari_selected`, pairwise F1/recall, cross-identity edge rate, largest-cluster share, singleton rate
- **Controlled**: MegaDescriptor, raw preprocessing, `k=20`, `b=20`, mutual KNN on, no local matching, no calibration, connected-components clustering

## Evaluation

### Planned Config Contract

This experiment defines the future retrieval augmentation extension:

```yaml
retrieval:
  k: 20
  b: 20
  mutual_knn: true
  augmentation:
    method: "none"  # {"none", "aqe", "dba", "aqe_dba"}
    top_m: 10
    alpha: 3.0
    rounds: 1
```

### Success Criteria

- Descriptor augmentation support is implemented at the retrieval stage with a stable config contract.
- At least one augmentation variant improves weighted or macro ARI relative to the raw control.
- Combined AQE+DBA is only promoted if it improves ARI or graph purity without worsening Lynx collapse or Salamander fragmentation.

## Limitations

- The current pipeline does not yet implement descriptor augmentation at the retrieval stage, so these configs are interface stubs rather than executable controls today.
- AQE and DBA may help only when the base top-neighbor set is already somewhat reliable.
- Texas remains diagnostic only and should not override the decision on labeled datasets.
