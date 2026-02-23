# Results: 003-kornia-ablation

**Date Completed**: 2026-02-20
**Author**: evan

## Summary

Yes. Every Kornia-enabled setting improved ARI over `no-kornia`, and `both-kornia` performed best overall on validation metrics.

**Verdict**: confirmed

## Sweep Table

| Setting | ARI | Pairwise F1 | Pairwise Recall | B-cubed F1 | #Clusters | #Singletons | Runtime (s) | Notes |
|---------|-----|-------------|------------------|------------|-----------|-------------|-------------|-------|
| no-kornia | 0.2035 | 0.2048 | 0.2143 | 0.8337 | 572 | 505 | 526 | baseline, fastest |
| keynet-only | 0.3400 | 0.3405 | 0.2250 | 0.8502 | 598 | 529 | 952 | +0.1365 ARI vs baseline |
| disk-only | 0.3454 | 0.3458 | 0.2143 | 0.8578 | 613 | 557 | 815 | best single Kornia config |
| both-kornia | 0.3771 | 0.3775 | 0.2393 | 0.8611 | 611 | 557 | 914 | best overall metrics |

## Analysis

Kornia channels are beneficial in this salamander setup: best ARI improved from `0.2035` (no Kornia) to `0.3771` (both Kornia), a large absolute gain (`+0.1736`). Pairwise recall also increased from `0.2143` to `0.2393` in the best setting.

Runtime increased materially when enabling Kornia (roughly `+55%` to `+81%` vs baseline), so the tradeoff is quality vs cost. Given the size of the ARI gain, keeping Kornia is justified for quality-focused runs.

Weight diagnostics indicate optimization behavior can be unstable across settings (for example, near-zero assigned weight to some channels despite metric gains), suggesting a follow-up on fusion regularization or multi-start optimization is worthwhile.

## Artifacts

| Type | Location |
|------|----------|
| Logs | `experiments/salamander/003-kornia-ablation/artifacts/slurm-*.out` |
| Run outputs | `experiments/salamander/003-kornia-ablation/artifacts/*` |
| Job IDs | `26371_0` (no-kornia), `26371_1` (keynet-only), `26371_2` (disk-only), `26371_3` (both-kornia) |

## Next Steps

- [x] Use best channel set in fusion ablation (`004-fusion-ablation`).
- [ ] Run a repeat with 2-3 seeds to confirm ranking stability.
- [ ] Test fusion optimization safeguards (e.g., multi-start, mild weight floor) to reduce weight-collapse behavior.

**Leads to**: use `both-kornia` as default for salamander quality runs, with a small robustness sweep on fusion optimization.
