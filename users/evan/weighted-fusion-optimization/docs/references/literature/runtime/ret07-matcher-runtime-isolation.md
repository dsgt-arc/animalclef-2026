# Reference: RET-07 Matcher Runtime Isolation

**Source**: https://pytorch.org/get-started/previous-versions/ ; https://github.com/url-kaist/MambaGlue ; https://github.com/leoluxxx/JamMa ; https://raw.githubusercontent.com/leoluxxx/JamMa/master/environment.yaml
**Date Captured**: 2026-03-22
**Type**: documentation
**Why It Matters Here**: `RET-07` mixes a workspace MegaDescriptor control with upstream matcher repos that document older CUDA and Python stacks, so the launcher needs runtime isolation instead of forcing one CUDA userspace onto every task.

## Summary

PyTorch documents CUDA wheels as explicit build targets such as `cu118`, `cu128`, and `cu129`, rather than as a generic "any 12.x" install. The public MambaGlue README lists a tested environment of Ubuntu 20.04, CUDA 11.8, PyTorch 2.1.0, and Python 3.8. The public JamMa repo ships an `environment.yaml` with `python=3.8`, and its README install block requires `mamba-ssm==2.0.3`.

For this workspace, that means the MegaDescriptor control should stay on the normal workspace Torch runtime that already matches the rest of the repo. JamMa still reasonably needs an experiment-local legacy stack, while MambaGlue should stay on the workspace runtime in this experiment because its adapter depends on `wildlife_tools`, which is not available in the legacy Python 3.8 matcher env. Forcing the RET-07 control task through the matcher CUDA module is outside the normal launcher pattern here and is the most plausible explanation for the repeated control-side `CUBLAS_STATUS_INVALID_VALUE` crash. That last sentence is an inference from the repo-local evidence plus the upstream runtime requirements.

## Key Takeaways

- Treat the workspace MegaDescriptor control and the MambaGlue or JamMa matcher branches as separate runtime concerns.
- Keep the control task on the workspace Torch build instead of injecting the matcher CUDA module into task `0`.
- Use the dedicated Python 3.8 matcher environment only for the matcher branches that actually need it.
- Keep MambaGlue on the workspace runtime unless the feature-extraction dependency stack changes.
- Document the split in the launcher so future retries do not accidentally reintroduce the mixed-runtime failure.

## Evidence Or Claims Worth Testing

- If the control task runs under the plain workspace runtime while matcher tasks keep the legacy matcher stack, RET-07 should reach matcher scoring instead of failing in MegaDescriptor attention before the comparison starts.
- If a future failure remains after runtime isolation, the remaining issue is more likely to be model- or data-path specific than a CUDA userspace mismatch.

## Connections

- Related experiments: [014-salamander-mamba-jamma-shortlist-audit](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit)
- Related working-knowledge entries: [working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md)

## Action For This Workspace

- Default to adopt / test / ignore: adopt
- Concrete follow-up: keep `train.sbatch` split so task `0` restores the workspace runtime, task `1` runs MambaGlue on the workspace runtime, and task `2` can still load the matcher CUDA module and use `/scratch/esmit61/animalclef-2026/envs/matcher-py38/bin/python`.

## Confidence And Limits

- Confidence: medium-high
- Main limitation: the exact low-level cuBLAS failure is not directly explained by upstream docs; the runtime-mismatch diagnosis is a repo-local inference supported by the fact that the smoke control succeeded once task `0` stopped inheriting the matcher CUDA module.

## Raw Notes

- PyTorch previous-versions docs list CUDA wheel channels explicitly, including `cu118`, `cu128`, and `cu129`.
- MambaGlue README tested environment: Ubuntu 20.04, CUDA 11.8, PyTorch 2.1.0, Python 3.8.
- JamMa README install block: create env, install requirements, then `pip install mamba-ssm==2.0.3`.
- JamMa `environment.yaml` pins `python=3.8`.
