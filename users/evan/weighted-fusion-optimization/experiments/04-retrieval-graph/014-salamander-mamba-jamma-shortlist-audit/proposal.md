# Proposal: 014-salamander-mamba-jamma-shortlist-audit

**Status**: `materialized`
**Created**: 2026-03-21
**Author**: Codex

## Objective

- Primary metric: same-ID one-way shortlist pair recall at `B=300`
- Target scope: `SalamanderID2025` retrieval-only audit on full NxN pair scoring
- Decision target: determine whether MambaGlue or JamMa can rescue shortlist recall over the matched MegaDescriptor control strongly enough to justify more expensive downstream local matching.

## Compare Against

- Workspace shortlist anchor: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/008-global-backbone-shortlist-coverage-audit/results.md)
- Salamander dual-global follow-up: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit/results.md)
- Current retrieval-side XFeat follow-up: [proposal.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/010-xfeat-shortlist-augmentation-audit/proposal.md)
- Upstream notes: [mambaglue.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/retrieval/mambaglue.md), [jamma.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/retrieval/jamma.md)

## Background

You asked for the Salamander audit to use the `sam3_masked_rgb_square_pad` fixture with `megadescriptor-l-384` and `tta_vflip=true`, then test whether NxN MambaGlue or JamMa pair scoring can improve shortlist recall at `B=300` over that global cosine control.

The two upstream matchers are not drop-in equivalents. MambaGlue is a sparse local-feature matcher that is documented like a LightGlue-family matcher, while JamMa is a semi-dense pairwise matcher with its own encoder and coarse-to-fine pipeline. This experiment keeps them both in a retrieval-only harness so the question stays narrow: do they recover true Salamander pairs that the global descriptor misses, and how long does that cost?

## Method

### Variants

1. `global_control`
2. `mambaglue`
3. `mambaglue_rrf`
4. `jamma`
5. `jamma_rrf`

The materialized launcher uses three configs:

- one global-only control config
- one MambaGlue config that emits control, matcher-only, and fused outputs
- one JamMa config that emits control, matcher-only, and fused outputs

### Fixed Setup

| Component | Setting |
|-----------|---------|
| Species | `SalamanderID2025` |
| Global control | `megadescriptor-l-384` |
| Preprocessing | `sam3_masked_rgb_square_pad` |
| Global TTA | `tta_vflip=true` |
| Protocol | `full_labeled_train` |
| Retrieval depth | `k=300`, `B=300` |
| Fusion rule | reciprocal-rank fusion with `rrf_k=60` |
| Local/clustering | disabled; this is retrieval-only |

### Procedure

1. Build the MegaDescriptor Salamander control similarity matrix and `top-300` neighbor ranking.
2. Materialize the `sam3_masked_rgb_square_pad` Salamander images into an experiment-local preprocessing cache before the retrieval process starts.
3. Build the full NxN matcher score matrix on the same cached Salamander rows.
4. Derive a matcher-only `top-300` ranking.
5. Fuse global and matcher rankings with reciprocal-rank fusion.
6. Record the same shortlist metrics as RET-01, but pin the decision to `B=300`.
7. Record complementarity diagnostics: added pairs and added true pairs versus the global control.
8. Record runtime: preprocessing-cache build time, setup time, pair-scoring time, and effective pairs/sec.

## Evaluation

### Primary Metric

| Metric | Description |
|--------|-------------|
| one-way same-ID pair recall at `B=300` | direct measure of whether the matcher rescues shortlist coverage |

### Secondary Metrics

| Metric | Description |
|--------|-------------|
| mutual pair recall / precision at `B=300` | stricter graph view |
| `mAP@10`, `mAP@100`, `mAP@300` | ranking quality |
| mean query recall | per-query positive recovery |
| added true pairs vs global | complementarity check |
| runtime | practical cost of using the matcher as a retrieval augmenter |

## Success Criteria

- `mambaglue_rrf` or `jamma_rrf` improves one-way `R@300` over the matched global control.
- The improvement is driven by real added true pairs rather than only by noisier late-list reordering.
- Runtime is low enough that the branch remains realistic as a retrieval-side precursor to stronger downstream local matchers.

## Limitations

- Retrieval-only; no ARI claim.
- Upstream matcher repos are research code rather than stable library packages, so the harness is intentionally experiment-local.
- JamMa and MambaGlue expose different API shapes, so the first pass uses best-effort adapters and explicit env-path knobs for local checkouts and weights.

## How To Run

### Preferred Launcher Path

Use the checked-in SLURM launcher. Task `0` runs the MegaDescriptor control, tasks `1` and `2` wait for the control artifacts, and then reuse them through `--control-run-dir` instead of recomputing the control branch.

```bash
sbatch \
  --export=ALL,\
JAMMA_PYTHON=/scratch/esmit61/animalclef-2026/envs/matcher-py38/bin/python,\
MAMBAGLUE_RUNTIME_MODE=workspace,\
RUN_DIR_SUFFIX=-runtimefix6 \
  experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/train.sbatch
```

### Environment Notes

- The control branch stays on the workspace `uv` environment.
- MambaGlue should stay on the workspace environment for this experiment because the adapter depends on `wildlife_tools`, which is not available in the legacy matcher-py38 path.
- JamMa should use a dedicated Python `3.8` env that is closer to the upstream matcher docs.
- `MAMBAGLUE_PYTHON` is intentionally left unset in the preferred path.
- `JAMMA_PYTHON` is used only for array task `2`.
- `MATCHER_PYTHON` still works as a compatibility fallback, but do not use it to set MambaGlue implicitly to the legacy matcher env.

### Scratch Matcher Env Bootstrap

If `/scratch/esmit61/animalclef-2026/envs/matcher-py38` does not exist yet, build it like this for JamMa:

```bash
micromamba create -y -p /scratch/esmit61/animalclef-2026/envs/matcher-py38 python=3.8 pip

export PIP_CACHE_DIR=/scratch/esmit61/animalclef-2026/.pip-cache
micromamba run -p /scratch/esmit61/animalclef-2026/envs/matcher-py38 \
  python -m pip install \
  --index-url https://download.pytorch.org/whl/cu118 \
  torch==2.1.0 torchvision==0.16.0

module load nvhpc-hpcx-cuda12/25.7
export CUDA_HOME=/opt/nvidia/hpc_sdk/Linux_x86_64/25.7/cuda/12.9
export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/targets/x86_64-linux/lib:${LD_LIBRARY_PATH:-}"

micromamba run -p /scratch/esmit61/animalclef-2026/envs/matcher-py38 \
  python -m pip install \
  kornia==0.7.0 \
  einops==0.8.1 \
  omegaconf==2.3.0 \
  loguru==0.7.3 \
  yacs==0.1.8 \
  timm==0.9.16 \
  packaging==24.2 \
  opencv-python==4.10.0.84 \
  ninja==1.11.1.3 \
  mamba-ssm==2.0.3

micromamba run -p /scratch/esmit61/animalclef-2026/envs/matcher-py38 \
  python -m pip install \
  matplotlib==3.7.5 \
  pandas==2.0.3 \
  scipy==1.10.1 \
  scikit-learn==1.3.2 \
  luigi==3.6.0
```

### Useful Knobs

- `RUN_DIR_SUFFIX=-<tag>`: write a fresh artifact root for a retry.
- `AUDIT_LIMIT_ITEMS=<n>`: run a smaller labeled subset for debugging.
- `PREPROCESS_SEG_DEVICE=cpu`: default and recommended for the cache-building step unless the preprocessing issue is explicitly being revisited.
- `CONTROL_WAIT_TIMEOUT_SECONDS=<seconds>`: change how long matcher tasks wait for task `0`.
