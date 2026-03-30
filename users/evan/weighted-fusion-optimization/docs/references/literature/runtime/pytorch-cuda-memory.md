# Reference: PyTorch CUDA Memory Management

**Source**: https://docs.pytorch.org/docs/stable/notes/cuda.html
**Date Captured**: 2026-03-21
**Type**: documentation
**Why It Matters Here**: The failed XFeat shortlist runs requested far more GPU memory than the device capacity, and the PyTorch allocator docs clarify which memory knobs can help fragmentation and which cannot fix a fundamentally oversized allocation.

## Summary

PyTorch documents the `PYTORCH_ALLOC_CONF` / `PYTORCH_CUDA_ALLOC_CONF` allocator controls, including `backend`, `max_split_size_mb`, and `roundup_power2_divisions`. The docs are explicit that `max_split_size_mb` is a last-resort knob for workloads that are aborting because of inactive split blocks. It is useful for fragmentation debugging, but it does not make an inherently oversized tensor allocation feasible.

## Key Takeaways

- Use `memory_stats()` and `memory_summary()` when diagnosing allocator behavior.
- `max_split_size_mb` is a fragmentation mitigation, not a substitute for reducing tensor size.
- `cudaMallocAsync` is available only on CUDA 11.4+ and changes allocator behavior process-wide.
- When a workload is asking for much more memory than the GPU capacity, the real fix is to reduce the size of the live tensors, batch size, or chunking strategy.

## Evidence Or Claims Worth Testing

- The XFeat shortlist audit should reduce `top_k`, `pair_batch_size`, or descriptor-axis chunking before trying allocator tuning.
- If a future workload is only slightly over memory due to fragmentation, `memory_summary()` plus selective `PYTORCH_ALLOC_CONF` tuning may help.

## Connections

- Related experiments: [010-xfeat-shortlist-augmentation-audit](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/010-xfeat-shortlist-augmentation-audit), [013-salamander-xfeat-preproc-threshold-sweep](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/013-salamander-xfeat-preproc-threshold-sweep)

## Action For This Workspace

- Default to adopt / test / ignore: adopt
- Concrete follow-up: treat allocator tuning as secondary. First shrink the XFeat pairwise cosine workload in the experiment-local script.

## Confidence And Limits

- Confidence: high
- Main limitation: allocator guidance helps only if the workload is near the boundary. It will not rescue a request that is dramatically larger than device capacity.
