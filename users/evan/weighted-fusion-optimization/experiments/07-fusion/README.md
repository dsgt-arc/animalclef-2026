# Fusion Experiments

This folder tracks experiments that combine global and local evidence into a single similarity matrix.

## Scope

- `fusion.method` sweeps
- `equal_average`, `linear` (`optimizer=powell|random_dirichlet|differential_evolution`), `logistic`, `xgboost`
- alpha tuning and local-score normalization
- per-channel weight learning
- species-specific fusion recipes

## Typical Questions

- Does learned fusion beat equal averaging?
- Which local channels deserve non-zero weight?
- Is one fusion method more robust across folds and species?

## New Experiment

Copy `../000-template` into a new `NNN-name/` folder and log learned weights or model settings in `results.md`.
Experiments that opt into `AC_CODEX_AUTO_REVIEW=1` while using the shared `scripts/slurm/common_job_status.sh` hook will write `_status/codex-review.json` and `_status/codex-review.md` after the job finishes. By default, those review artifacts are now suppressed.

## Active Experiments

- `001-salamander-a0-finalist-fusion`: dedicated raw-A0 Salamander finalist-fusion pack for `equal_average` vs weighted linear fusion and later grouped-CV confirmation.
- `002-salamander-a0-wildlife-multichannel-route-decision`: grouped-CV route-and-fusion pack for the default wildlife core stack `ALIKED + DISK + SIFT + SUPERPOINT`, with optional `LoFTR` override.
- `003-salamander-a0-all-matchers-platt`: grouped-CV direct-comparison pack that keeps the raw `matches + platt + equal_average` route fixed and adds the full wildlife-tools plus Kornia local stack to test naive "use everything" fusion.
- `004-salamander-a0-fusion-confirmation-matrix`: staged grouped-CV confirmation pack for the post-implementation Salamander route, covering backend/optimizer confirmation, wildlife-only subsets, narrow Kornia add-ons, curated mixed finalists, and a final all-channel stress audit.
- `007-salamander-a0-b050-threshold-modernization`: staged grouped-CV pack for the Salamander `B=50` route question, covering single-vs-multi threshold channels, a `sum_confidence` / `mean_confidence` soft-summary challenger, `matches` vs `match_ratio`, calibration choice, local evidence budget, and later weighted or learned fusion.
