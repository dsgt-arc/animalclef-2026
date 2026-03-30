# Salamander Proof Ladder Pack

This folder organizes the reviewed Salamander-only ARI reruns into one place so you can run them in a fixed order without jumping across tracks.

It separates two use cases:

1. `proof_ladder`
   Run the clean baseline-to-best chain that currently supports the workspace's Salamander narrative.
2. `full_audit`
   Run the wider reviewed branch set, including near-miss challengers and historical branch checks that are still useful for auditability.

## Files

- `configs/`
  - pinned Salamander-only grouped-CV configs copied from the reviewed experiment states
- `manifests/proof_ladder.txt`
  - clean improvement chain:
    1. A0 baseline
    2. square-pad preprocessing
    3. raw-branch `tta-vflip`
    4. `SAL-08` `le448-kp1536`
- `manifests/full_audit.txt`
  - broader Salamander-only rerun order:
    1. A0 baseline
    2. A0 + `tta_hflip` + `tta_vflip`
    3. square-pad preprocessing
    4. body-ratio non-TTA
    5. raw-branch `tta-vflip`
    6. body-ratio `tta-vflip`
    7. raw-avg multiview challenger
    8. `SAL-08` `le448-kp1536`
- `submit_chain.sh`
  - submits the configs from one manifest as a dependency chain
- `run_cross_val_config.sbatch`
  - generic grouped-CV launcher for any config in this pack
- `proposal.md`
  - why this pack exists
- `results.md`
  - placeholder for future rerun review

## Recommended Use

Run the clean proof ladder first:

```bash
./experiments/10-species-specialized/004-salamander-proof-ladder/submit_chain.sh
```

Run the wider branch audit when you want the full Salamander-only story:

```bash
./experiments/10-species-specialized/004-salamander-proof-ladder/submit_chain.sh full_audit
```

If you want a single rung only, submit the generic launcher directly:

```bash
sbatch \
  --export=ALL,CONFIG_PATH=experiments/10-species-specialized/004-salamander-proof-ladder/configs/05-raw-tta-vflip-cv.yaml,RUN_NAME=05-raw-tta-vflip-cv,RUN_DIR=experiments/10-species-specialized/004-salamander-proof-ladder/artifacts/manual/05-raw-tta-vflip-cv \
  experiments/10-species-specialized/004-salamander-proof-ladder/run_cross_val_config.sbatch
```

## Output Layout

`submit_chain.sh` writes each step to:

`experiments/10-species-specialized/004-salamander-proof-ladder/artifacts/<manifest>/<run-name>/`

That keeps the proof ladder and the wider audit separate while preserving one status bundle and one `cv_summary.json` root per rung.

## Current Interpretation

The current clean improvement ladder remains:

1. A0 baseline `0.1870`
2. `003` square-pad preprocessing `0.2752`
3. `008` raw-branch `tta-vflip` `0.2821`
4. `SAL-08` `le448-kp1536` `0.3141`

The extra configs in `full_audit` are there to show why nearby branches were not promoted, not because they replace the clean ladder.
