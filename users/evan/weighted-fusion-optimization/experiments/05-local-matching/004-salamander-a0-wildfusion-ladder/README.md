# Salamander A0 WildFusion Ladder

This folder is now the shared infrastructure pack for the raw-A0 Salamander WildFusion-style ladder.

It keeps the shared:

- base configs
- materializer
- generic runner launchers
- shared submission helper

Phase-specific launch paths now live in cleaner experiment-track folders:

- pairbench: [005-salamander-a0-pairbench-screen](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/005-salamander-a0-pairbench-screen)
- wildlife-tools ARI and calibration: [001-salamander-a0-wildlife-calibration-ladder](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/001-salamander-a0-wildlife-calibration-ladder)
- Kornia ARI and calibration: [002-salamander-a0-kornia-calibration-ladder](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/002-salamander-a0-kornia-calibration-ladder)
- finalist fusion: [001-salamander-a0-finalist-fusion](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/001-salamander-a0-finalist-fusion)

It is built to answer the sequence:

1. which local channels improve raw A0 at the chosen shortlist budget?
2. does calibration help each channel?
3. after single-channel winners are known, does weighted fusion beat the best single channel?

`SAL-16` is now resolved. The default branch for this pack is the winning raw-A0 shortlist density:

- `k300_b300`

The older losing branch remains available only for historical back-checks:

- `k050_b050`

It also includes the first repo-native `kornia + LightGlue` channel: `kornia_disk_lg`.

## Files

- `configs/base-a0-k050-b050.yaml`
- `configs/base-a0-k300-b300.yaml`
- `scripts/materialize_wildfusion_ladder_configs.py`
- `run_pair_bench_config.sbatch`
- `run_single_fold_config.sbatch`
- `run_cross_val_config.sbatch`
- `submit_selected_phase.sbatch`
- `proposal.md`
- `results.md`

## Typical Workflow

### Fastest Path

For new work, prefer the phase-specific wrappers above.

Use the shared [submit_selected_phase.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/submit_selected_phase.sbatch) only when you intentionally want one umbrella entry point.

Use [submit_selected_phase.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/submit_selected_phase.sbatch) when you want one command that:

- materializes the chosen `k300` phase
- selects one or more exact run names
- submits them with the correct runner script

Examples:

```bash
PHASE=pairbench \
CONFIG_NAMES_CSV=004-sal17-k300_b300-pairbench-wt-aliked-lg \
sbatch experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/submit_selected_phase.sbatch
```

```bash
PHASE=ari_wt \
CONFIG_NAMES_CSV=004-sal17-k300_b300-ari_wt-wt-aliked-lg-cal-none \
sbatch experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/submit_selected_phase.sbatch
```

```bash
PHASE=ari_kornia \
CONFIG_NAMES_CSV=004-sal17-k300_b300-ari_kornia-kornia-disk-lg-cal-none \
sbatch experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/submit_selected_phase.sbatch
```

Preview without submitting:

```bash
DRY_RUN=1 PHASE=pairbench bash experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/submit_selected_phase.sbatch
```

### 1. Materialize wildlife-tools pair-benchmark configs

```bash
uv run python experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/scripts/materialize_wildfusion_ladder_configs.py \
  --output-dir experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/artifacts/generated/pairbench-k300 \
  --phase pairbench
```

If you explicitly want the losing historical branch, add `--budget-branch k050_b050`.
`selected` and `winning` are accepted aliases and both currently resolve to `k300_b300`.

### 2. Submit one pair-benchmark config

```bash
sbatch --export=ALL,CONFIG_PATH=<config>,RUN_NAME=<name>,RUN_DIR=<output> \
  experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/run_pair_bench_config.sbatch
```

### 3. Materialize single-channel ARI discovery configs

Wildlife-tools:

```bash
uv run python experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/scripts/materialize_wildfusion_ladder_configs.py \
  --output-dir experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/artifacts/generated/ari-wt-k300 \
  --phase ari_wt
```

Kornia, including `kornia_disk_lg`:

```bash
uv run python experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/scripts/materialize_wildfusion_ladder_configs.py \
  --output-dir experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/artifacts/generated/ari-kornia-k300 \
  --phase ari_kornia
```

### 4. Submit one single-fold ARI config

```bash
sbatch --export=ALL,CONFIG_PATH=<config>,RUN_NAME=<name>,RUN_DIR=<output> \
  experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/run_single_fold_config.sbatch
```

### 5. Materialize finalist fusion configs after winners are known

```bash
uv run python experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/scripts/materialize_wildfusion_ladder_configs.py \
  --output-dir experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/artifacts/generated/fusion-k300 \
  --phase finalist_fusion \
  --channel-names-csv wt_aliked_lg,wt_disk_lg
```

`finalist_fusion` currently pins `clustering.method=agglo` for comparability with the earlier Salamander finalist-fusion ladder. The pipeline itself now supports backend-agnostic weighted linear fusion.

### 6. Cross-val confirm only winners

```bash
sbatch --export=ALL,CONFIG_PATH=<config>,RUN_NAME=<name>,RUN_DIR=<output> \
  experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/run_cross_val_config.sbatch
```
