# Animal Re-ID Canonicalization References

This folder captures non-AnimalCLEF papers that are directly relevant to canonical views, texture unwrapping, and geometry-aware normalization for animal re-identification.

Use these when a task depends on:

- deciding whether a simple orientation-normalization experiment is enough
- evaluating whether to build a heavier UV-unwrapping pipeline
- understanding the difference between coarse metadata rotation and true texture canonicalization

## Captured References

1. [normal-guided-garment-uv-prediction.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/animal-reid-canonicalization/normal-guided-garment-uv-prediction.md)
2. [unsupervised-pelage-pattern-unwrapping.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/animal-reid-canonicalization/unsupervised-pelage-pattern-unwrapping.md)

## Practical Takeaway For This Repo

- Phase 1: test cheap metadata-driven Salamander orientation canonicalization first.
- Phase 2 only if Phase 1 works: consider UV-style texture unwrapping as a heavier species-specialized branch.
- Do not conflate the two. Label rotation is a light preprocessing ablation; UV unwrapping is a new modeling subsystem.
