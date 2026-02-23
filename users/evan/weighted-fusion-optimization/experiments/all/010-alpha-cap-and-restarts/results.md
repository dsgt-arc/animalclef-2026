# Results: 010-alpha-cap-and-restarts

**Date Completed**: YYYY-MM-DD
**Author**: evan

## Summary

[One-line conclusion on alpha cap and restart effects.]

**Verdict**: [confirmed | rejected | inconclusive]

## Per-Dataset ARI Table

| Setting | Lynx ARI | Salamander ARI | SeaTurtle ARI | Notes |
|---------|----------|----------------|---------------|-------|
| alpha095-r2-control |  |  |  | baseline cap |
| alpha100-r2 |  |  |  |  |
| alpha100-r8 |  |  |  |  |

## Fusion Behavior

| Setting | Dataset | alpha | Top local weight(s) | Runtime (s) |
|---------|---------|-------|---------------------|-------------|
| [config] | [dataset] | [value] | [channel: weight] | [value] |

## Analysis

[Interpret whether alpha cap and restart count materially changed fusion quality.]

## Artifacts

| Type | Location |
|------|----------|
| Logs | `experiments/all/010-alpha-cap-and-restarts/artifacts/slurm-*.out` |
| Run outputs | `experiments/all/010-alpha-cap-and-restarts/artifacts/*` |
| ARI summary | `python experiments/all/collect_ari_table.py --root experiments/all --format md` |

## Next Steps

- [ ] If winner is clear, promote to next all-dataset baseline.
- [ ] Re-run winner with extra seed.
