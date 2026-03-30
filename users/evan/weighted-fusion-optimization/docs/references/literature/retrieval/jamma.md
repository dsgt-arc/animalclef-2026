# Reference: JamMa

**Source**: https://github.com/leoluxxx/JamMa and https://arxiv.org/html/2503.03437v1
**Date Captured**: 2026-03-21
**Type**: documentation
**Why It Matters Here**: JamMa is the second requested Salamander NxN matcher branch, and it represents a different design point from MambaGlue: semi-dense pairwise matching rather than sparse local-feature matching.

## Summary

JamMa is described as an ultra-lightweight local feature matcher with Joint Mamba. The public repo is more inference-oriented than MambaGlue: it ships `environment.yaml`, `requirements.txt`, a `demo/demo.py` pair-matching example, and a `test.py` evaluation entrypoint. The README explicitly requires `pip install mamba-ssm==2.0.3` and notes that installing from a wheel is much faster.

## Key Takeaways

- The repo includes a concrete install recipe: create the conda env, install requirements, then install `mamba-ssm==2.0.3`.
- The README exposes a demo path for matching image pairs and generating visualizations.
- The repo uses a Lightning-based evaluation stack (`PL_JamMa`) and config files, which means the cleanest workspace integration is probably through a thin adapter rather than rewriting model internals.
- JamMa is presented as a lightweight pair matcher, not a global descriptor or retrieval backbone.

## Evidence Or Claims Worth Testing

- A semi-dense matcher could add shortlist complementarity on Salamander even if sparse-keypoint matchers are limited by detector coverage.
- If JamMa is fast enough on NxN Salamander, it could be a practical first-stage pair scorer before stronger downstream local verification.

## Connections

- Related experiments: [014-salamander-mamba-jamma-shortlist-audit](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit)
- Related working-knowledge entries: [working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md)

## Action For This Workspace

- Default to adopt / test / ignore: test
- Concrete follow-up: use the experiment-local adapter to compare `jamma` and `jamma_rrf` against the Salamander MegaDescriptor control at `B=300`, while recording runtime and added true pairs.

## Confidence And Limits

- Confidence: medium-high
- Main limitation: the public repo is still research code and its easiest documented entrypoints are demo/test scripts, so the workspace adapter must bridge that code into a repeatable NxN audit path.

## Raw Notes

- README install block: `conda env create -f environment.yaml`, `pip install -r requirements.txt`, `pip install mamba-ssm==2.0.3`.
- README says `We provide a simple demo for matching image pairs and generating visualizations`.
- `test.py` imports `PL_JamMa`, `get_cfg_defaults`, and Lightning data modules, which is the main clue for experiment-local adapter wiring.
