# Global Embedding Experiments

This folder tracks experiments that change the global descriptor side of the pipeline.

## Scope

- model selection and per-species model routing
- `global.primary_model` / `global.secondary_model`
- TTA, resize mode, and image size
- preprocessing view selection for global features
- multiview pooling and late global fusion

## Typical Questions

- Which global model is best per species?
- Does a second global model help enough to justify cost?
- Which view pool gives the best ARI without hurting other species?

## Active Experiments

- [001-salamander-multiview-retrieval-sweep](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/03-global-embeddings/001-salamander-multiview-retrieval-sweep): current Salamander multiview retrieval follow-up pinned to the reviewed `008` `tta-vflip` winner
- [002-seaturtle-multiview-retrieval-sweep](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/03-global-embeddings/002-seaturtle-multiview-retrieval-sweep): first SeaTurtle multiview retrieval follow-up pinned to the reviewed raw MegaDescriptor baseline, using `raw` plus `crop_black` as the code-safe first pass

## New Experiment

Copy `../000-template` into a new `NNN-name/` folder and add `configs/`, `artifacts/`, and `train.sbatch` as needed.
