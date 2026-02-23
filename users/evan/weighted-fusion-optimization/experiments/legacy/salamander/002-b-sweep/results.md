# Results: 002-b-sweep

**Date Completed**: 2026-02-20
**Author**: evan

## Summary

Top-`B` shortlist size materially changes the quality/runtime tradeoff: `b=50` gave the best ARI and B-cubed F1, while `b=100` gave the best pairwise recall but at much higher runtime.

**Verdict**: confirmed

## Sweep Table

| b | Runtime (s) | ARI | Pairwise F1 | Pairwise Recall | #Clusters | #Singletons | Notes |
|---|-------------|-----|-------------|------------------|-----------|-------------|-------|
| 25 | 641 | 0.2814 | 0.2827 | 0.2813 | 463 | 374 | fastest, weakest ARI |
| 50 | 873 | 0.4051 | 0.4058 | 0.2917 | 528 | 456 | best ARI/B-cubed balance |
| 100 | 1367 | 0.4017 | 0.4026 | 0.3229 | 428 | 273 | best recall, much slower |

## Analysis

The sweep confirms a non-linear tradeoff:

- Going from `b=25` to `b=50` gives a large ARI gain (`+0.1237`) at moderate runtime increase (`+36%`).
- Going from `b=50` to `b=100` does not improve ARI (slight drop of `-0.0034`), but improves pairwise recall (`+0.0312`) and reduces singleton count.
- Runtime cost from `b=50` to `b=100` is high (`+57%`), driven by many more local pair evaluations.

Recommendation:

- Use `b=50` as the default setting for balanced quality/runtime.
- Use `b=100` only for recall-focused analyses where extra runtime is acceptable.

Note: this sweep used smaller calibration/validation caps (`n_calib=180`, `n_val=320`) than experiments `001/003/004`, so cross-experiment comparisons should be made carefully.

## Artifacts

| Type | Location |
|------|----------|
| Logs | `experiments/salamander/002-b-sweep/artifacts/slurm-*.out` |
| Run outputs | `experiments/salamander/002-b-sweep/artifacts/b025`, `b050`, `b100` |
| Job IDs | `26369_0` (`b025`), `26369_1` (`b050`), `26369_2` (`b100`) |

## Next Steps

- [x] Promote `b=50` into follow-up salamander experiments.
- [ ] Run a targeted recall-focused test with `b=100` + tuned clustering objective.
- [ ] Optionally sweep `k` and calibration caps (`n_calib`, `n_val`) jointly with `b`.

**Leads to**: keep `retrieval.b=50` as default, with optional `b=100` mode for recall-heavy experiments.
