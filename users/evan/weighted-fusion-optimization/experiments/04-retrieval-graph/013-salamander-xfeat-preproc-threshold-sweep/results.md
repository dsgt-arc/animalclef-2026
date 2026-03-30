# Results: 013-salamander-xfeat-preproc-threshold-sweep

**Status**: `invalidated`
**Date Updated**: 2026-03-21
**Author**: Codex
**Decision Impact**: do not rerun this Salamander XFeat matrix unchanged. The current NxN pairwise implementation is invalid at the requested settings because every XFeat branch hit GPU OOM before producing shortlist metrics.

## Summary

This experiment launched as array `28607`. The matched global control completed, but all six XFeat variants failed before writing valid retrieval summaries. The shared failure mode is the pairwise mutual-NN count kernel in [run_xfeat_shortlist_audit.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/010-xfeat-shortlist-augmentation-audit/scripts/run_xfeat_shortlist_audit.py#L927): it forms a dense cosine tensor with `torch.bmm(feats1, feats2.transpose(1, 2))`, which scales as `batch_size * top_k * top_k`.

At the actual launch settings, the configs pushed that path far past practical memory limits. The failed variants all used `top_k=4096` and `pair_batch_size=2048`, for example [salamander-xfeat-maskcrop02-singlescale65-rrf.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/013-salamander-xfeat-preproc-threshold-sweep/configs/salamander-xfeat-maskcrop02-singlescale65-rrf.yaml). The representative failure requested about `127.94 GiB` in one batched cosine call, so this is not a borderline-fragmentation issue and allocator tuning alone will not rescue it.

Because no XFeat branch completed, this experiment does not answer the intended preprocessing question. The immediate fix is to reduce pairwise memory pressure in the experiment-local XFeat script before relaunching:

1. Chunk the descriptor-axis search instead of materializing the full `K x K` cosine tensor. That exact chunked mutual-NN path is now implemented in the experiment-local XFeat audit script at [run_xfeat_shortlist_audit.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/010-xfeat-shortlist-augmentation-audit/scripts/run_xfeat_shortlist_audit.py).
2. Keep the sweep on a much smaller live pair batch. The `RET-06` configs now request `pair_batch_size: 32` plus `pair_similarity_chunk_size: 128`, and the script also auto-caps oversized requests to a safe effective batch size.
3. Keep these changes in the experiment-local XFeat audit script until reviewed; do not promote them into `src/`.

## Compare Against

- Competition host baseline reference: [animalclef-2026-baseline.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/examples/animalclef-2026-baseline.py)
- Workspace retrieval controls: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/008-global-backbone-shortlist-coverage-audit/results.md) and [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit/results.md)
- XFeat reference experiment: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/010-xfeat-shortlist-augmentation-audit/results.md)

## Reproducibility

- Config path root: [configs/](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/013-salamander-xfeat-preproc-threshold-sweep/configs)
- Output dir root: [artifacts/](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/013-salamander-xfeat-preproc-threshold-sweep/artifacts)
- Launcher: [train.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/013-salamander-xfeat-preproc-threshold-sweep/train.sbatch)
- Audit script: [run_xfeat_shortlist_audit.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/010-xfeat-shortlist-augmentation-audit/scripts/run_xfeat_shortlist_audit.py)
- Dataset scope: `SalamanderID2025`
- Split strategy / protocol: `full_labeled_train`
- Requested shortlist budget: `B=300`
- Seed: `42`
- Job ID(s): array `28607` launched on 2026-03-21

## Artifact Validity Checks

- Log health: array `28607` finished with one successful control and six failed XFeat branches. The representative failure in [slurm-28607_1.err](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/013-salamander-xfeat-preproc-threshold-sweep/artifacts/slurm-28607_1.err) is `torch.OutOfMemoryError: Tried to allocate 127.94 GiB`.
- Partial-dataset caveat: intentional retrieval-only Salamander audit
- Submission / summary integrity: only the matched global control wrote a valid summary. None of the six XFeat branches produced reviewable retrieval outputs.
- Reused outputs or stale artifacts: none; this is the first launch for `RET-06`
- Status contract integrity: consistent with failure. The XFeat branch `_status/final.json` files show `state=failed`.
- Trust level: invalid for branch selection until an OOM-safe rerun exists

## Pipeline QA

- Config consistency: good. The failure is not a config parse problem; it is an execution-scale problem in the current pairwise XFeat kernel.
- Evaluation protocol issues: none beyond the retrieval-only caveat.
- Implementation concerns: the current XFeat audit code assumes that a full `pair_batch_size x top_k x top_k` cosine tensor is acceptable on GPU. That assumption is false for this Salamander NxN setting.
- Error summary: all six XFeat variants failed with the same OOM family while the control succeeded.

## Knowledge Update

- Working-knowledge change required now: no
- Why not: this is a failed retrieval-only run, so it provides no valid shortlist evidence.

## Artifacts

| Type | Location |
|------|----------|
| Proposal | [proposal.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/013-salamander-xfeat-preproc-threshold-sweep/proposal.md) |
| Configs | [configs/](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/013-salamander-xfeat-preproc-threshold-sweep/configs) |
| Launcher | [train.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/013-salamander-xfeat-preproc-threshold-sweep/train.sbatch) |
| Output root | [artifacts/](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/013-salamander-xfeat-preproc-threshold-sweep/artifacts) |
| Representative failed config | [salamander-xfeat-maskcrop02-singlescale65-rrf.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/013-salamander-xfeat-preproc-threshold-sweep/configs/salamander-xfeat-maskcrop02-singlescale65-rrf.yaml) |
| Representative failed run | [salamander-xfeat-maskcrop02-singlescale65-rrf](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/013-salamander-xfeat-preproc-threshold-sweep/artifacts/salamander-xfeat-maskcrop02-singlescale65-rrf) |

## Next Steps

- Relaunch with the patched experiment-local XFeat script and the reduced live pair-batch settings now checked into this experiment family.
- If runtime is still impractical after the exact chunked fix, switch the configs to the lighter documented XFeat keypoint preset before touching `src/`.
- Treat the current `28607` run as failure forensics only.
