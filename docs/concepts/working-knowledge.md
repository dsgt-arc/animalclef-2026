# Working Knowledge

This file is the shared, revisable record of what we currently believe is true from experiments.

Use it for statements like:

- "Current best-known Salamander global preprocessing is `sam3_masked_rgb_square_pad`."
- "Current evidence suggests horizontal flip helps more than TTA4 for this setup."
- "This older conclusion is now stale because the masking pipeline changed."

Do not treat this file as timeless truth. It is a collaboration aid and should be updated when better evidence arrives.

## Writing Rules

- Prefer "current best-known" over "best" unless the evidence is unusually strong.
- Tie every claim to a concrete experiment path and metric.
- Mark stale or invalidated findings instead of silently deleting history.
- Keep entries short enough to scan.

## Entry Template

### [Scope]

- Status: `current-best | supported | stale | invalidated`
- Claim: [one sentence in plain English]
- Evidence: [experiment path(s) and the metric(s) that support the claim]
- Why it matters: [how this should change future work]
- Revisit when: [what change or new evidence should trigger re-checking this]
- Updated: YYYY-MM-DD

## Current Entries

### SalamanderID2025 / Global Preprocessing

- Status: `current-best`
- Claim: Current best-known Salamander global preprocessing is `sam3_masked_rgb_square_pad`.
- Evidence: `users/evan/weighted-fusion-optimization/experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation` with `ari_selected=0.2752`, beating raw (`0.1543`), direct masked resize (`0.1844`), and full-frame square pad (`0.2534`) on the 2026-03-12 run.
- Why it matters: This is the strongest validated base to use when the goal is best absolute Salamander ARI.
- Revisit when: a stronger local stack, a different split protocol, or a different Salamander global backbone beats it on the same evaluation setup.
- Updated: 2026-03-13
