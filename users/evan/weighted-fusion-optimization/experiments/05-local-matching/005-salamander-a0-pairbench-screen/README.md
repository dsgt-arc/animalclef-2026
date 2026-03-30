# Salamander A0 Pairbench Screen

This pack is the cleaned-up home for the raw-A0 Salamander `pairbench` stage.

Use this directory when the question is:

- which wildlife-tools local channel is promising enough to carry into ARI runs?
- what is the runtime-per-pair tradeoff before clustering enters the picture?

This folder delegates to the shared `SAL-17` infrastructure in [004-salamander-a0-wildfusion-ladder](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/004-salamander-a0-wildfusion-ladder), but keeps the phase-specific launch path, manifests, and artifacts separate.

## Main Entry Point

- [submit_pairbench.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/005-salamander-a0-pairbench-screen/submit_pairbench.sbatch)

## Example

Run all default pair-benchmark channels on the selected `k300_b300` branch:

```bash
sbatch experiments/05-local-matching/005-salamander-a0-pairbench-screen/submit_pairbench.sbatch
```

Run only `wt_aliked_lg`:

```bash
CHANNEL_NAMES_CSV=wt_aliked_lg \
CONFIG_NAMES_CSV=004-sal17-k300_b300-pairbench-wt-aliked-lg \
sbatch experiments/05-local-matching/005-salamander-a0-pairbench-screen/submit_pairbench.sbatch
```

Preview without submitting:

```bash
DRY_RUN=1 bash experiments/05-local-matching/005-salamander-a0-pairbench-screen/submit_pairbench.sbatch
```
