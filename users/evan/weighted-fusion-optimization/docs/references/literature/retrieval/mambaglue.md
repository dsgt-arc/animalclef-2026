# Reference: MambaGlue

**Source**: https://github.com/url-kaist/MambaGlue and https://arxiv.org/html/2502.00462v1
**Date Captured**: 2026-03-21
**Type**: documentation
**Why It Matters Here**: This is the upstream matcher the Salamander shortlist audit needs to test as an NxN recall augmenter before spending more budget on downstream local verification.

## Summary

MambaGlue is presented as a fast local feature matcher that mixes Mamba and Transformer blocks. The public repo says the `main` branch contains the standard model, but it also says training, evaluation, and visualization are easier from the `glue-factory` and `hloc` branches. The same README still lists `Release demo code` and `Update branches` in the TODO section, so the repo should be treated as research code with an incomplete inference-facing UX rather than as a polished plug-and-play package.

## Key Takeaways

- Installation in the README is explicit: install `state-spaces/mamba`, then `python -m pip install -e .` inside the MambaGlue repo.
- The repo frames MambaGlue as a matcher over local features, not as a global embedding model.
- The README says the easiest evaluation paths are on the `glue-factory` and `hloc` branches, not the plain `main` branch.
- The tested environment in the README is older than this workspace: Ubuntu 20.04, CUDA 11.8, PyTorch 2.1.0, Python 3.8.

## Evidence Or Claims Worth Testing

- A LightGlue-like sparse matcher may recover true Salamander pairs that holistic cosine ranking misses, especially when the shortlist bottleneck is recall rather than mutual pruning.
- If the model really accepts arbitrary local features, the first practical workspace path is to pair it with an already-available extractor like SuperPoint rather than inventing a new feature branch.

## Connections

- Related experiments: [014-salamander-mamba-jamma-shortlist-audit](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit), [010-xfeat-shortlist-augmentation-audit](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/010-xfeat-shortlist-augmentation-audit)
- Related working-knowledge entries: [working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md)

## Action For This Workspace

- Default to adopt / test / ignore: test
- Concrete follow-up: keep the adapter experiment-local, require a local repo checkout path plus optional weights, and compare `matcher_only` plus `global+matcher_rrf` against the Salamander MegaDescriptor control at `B=300`.

## Confidence And Limits

- Confidence: medium
- Main limitation: the public repo does not present a clean demo/inference API on `main`, so adapter code will need best-effort import heuristics or branch-specific follow-up.

## Raw Notes

- README says `Main branch includes the standard MambaGlue model.`
- README says `you can easily train and evaluate the model and visualize the results on glue-factory branch and hloc branch`.
- README TODO still includes `Release demo code`.
