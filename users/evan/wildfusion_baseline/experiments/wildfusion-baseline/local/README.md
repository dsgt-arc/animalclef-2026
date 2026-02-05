# Local Baselines (Consolidated)

This README consolidates local matcher baseline experiments in `experiments/wildfusion-baseline/local/`.

## Key takeaways

- WhaleSharkID: LG-DISK/LG-SP/LG-ALIKED each add about +13.7 to +13.9 pp top-1 over None with slightly better ECE; all-lightglue reaches 0.8061 top-1 but ECE worsens and runtime is very long (about 10.3h).
- GZGC: LG-SP is best top-1 (0.9812, +7.89 pp) with slight ECE degradation; other LightGlue locals also improve accuracy.
- Calibration time dominates runtime for local columns (hours) vs global-only baselines (minutes).
- LoFTR and LightGlue-only "all" runs for GZGC remain pending.

## Common settings (unless noted)

- Priority extractor: `megadescriptor-l-384`
- Calibration: isotonic
- k=1, B=300
- Split: train_ratio=0.8, val_ratio_of_test=0.5, seed=0
- BBox: enabled
- Timing format: `total/fit/infer` wall seconds (fit = calibration, infer = wildfusion inference). Values are from timing JSON when present, otherwise from results notes (approx).

## WhaleSharkID (WS)

| ID | Local column | Status | Top-1 | ECE | Delta Top-1 vs None | Delta ECE vs None | Timing total/fit/infer (s) | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `local/003-ws-local-none` | None (global-only) | complete | 0.6397 | 0.0621 | +0.0000 | +0.0000 | 388/133/247 | baseline |
| `local/004-ws-local-lg-disk` | LG-DISK | complete | 0.7786 | 0.0560 | +0.1389 | -0.0061 | 10766/9814/946 | calibration dominates |
| `local/005-ws-local-lg-sp` | LG-SP | complete | 0.7771 | 0.0565 | +0.1374 | -0.0056 | 11693/10662/1026 | calibration dominates |
| `local/006-ws-local-lg-aliked` | LG-ALIKED | complete | 0.7786 | 0.0559 | +0.1389 | -0.0062 | 12891/11808/1076 | calibration dominates |
| `local/007-ws-local-loftr` | LoFTR | pending | TBD | TBD | TBD | TBD | TBD | no results JSON found |
| `local/008-ws-local-all` | all-lightglue (no LoFTR) | complete (artifacts) | 0.8061 | 0.0643 | +0.1664 | +0.0022 | 36964/34420/2536 | results.md pending; LoFTR excluded |

## GZGC (GiraffeZebraID)

| ID | Local column | Status | Top-1 | ECE | Delta Top-1 vs None | Delta ECE vs None | Timing total/fit/infer (s) | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `local/009-gzgc-local-none` | None (global-only) | complete | 0.9023 | 0.0515 | +0.0000 | +0.0000 | 358/131/220 | baseline |
| `local/010-gzgc-local-lg-disk` | LG-DISK | complete | 0.9474 | 0.0556 | +0.0451 | +0.0042 | 11937/11276/655 | calibration dominates |
| `local/011-gzgc-local-lg-sp` | LG-SP | complete | 0.9812 | 0.0544 | +0.0789 | +0.0029 | 13140/12456/678 | calibration dominates |
| `local/012-gzgc-local-lg-aliked` | LG-ALIKED | complete | 0.9624 | 0.0552 | +0.0602 | +0.0037 | 14436/13720/711 | calibration dominates |
| `local/013-gzgc-local-loftr` | LoFTR | pending | TBD | TBD | TBD | TBD | TBD | no results JSON |
| `local/014-gzgc-local-all` | all-lightglue (no LoFTR) | pending | TBD | TBD | TBD | TBD | TBD | pending run |

## Legacy sweeps (superseded by per-column runs)

### `local/001-ws-local-locals`

- Status: pending
- Coverage planned: None, LG-DISK, LG-SP, LG-ALIKED, LoFTR, all
- Artifacts: none recorded

### `local/002-gzgc-local-locals` (partial artifacts)

| Local column | Top-1 | ECE | Delta Top-1 vs None | Delta ECE vs None | Timing total/fit/infer (s) | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| None | 0.9023 | 0.0515 | +0.0000 | +0.0000 | 358/131/220 | baseline in sweep |
| LG-DISK | 0.9474 | 0.0556 | +0.0451 | +0.0042 | 11937/11276/655 | matches `local/010-gzgc-local-lg-disk` |
| LG-SP | 0.9812 | 0.0544 | +0.0789 | +0.0029 | 13140/12456/678 | matches `local/011-gzgc-local-lg-sp` |
| LG-ALIKED | 0.9624 | 0.0552 | +0.0602 | +0.0037 | 14436/13720/711 | matches `local/012-gzgc-local-lg-aliked` |

- Results are present in artifacts but `local/002-gzgc-local-locals/results.md` is still pending.
- LoFTR and all-lightglue columns are not present in the sweep artifacts.

## Missing values and gaps

- `local/001-ws-local-locals`: Date completed, metrics, timing, and job ID not recorded.
- `local/002-gzgc-local-locals`: results.md still pending; LoFTR/all columns missing from artifacts; job ID and verdict/date not recorded.
- `local/007-ws-local-loftr`: no results JSON, metrics, timing, or job ID.
- `local/008-ws-local-all`: results.md pending and cites canceled job 25175; artifacts exist but results.md lacks date, summary, metrics, timing, and verdict.
- `local/013-gzgc-local-loftr`: no results JSON, metrics, timing, or job ID.
- `local/014-gzgc-local-all`: no results JSON, metrics, timing, or job ID.
- Job IDs are `TBD` for completed per-column runs (`local/003-ws-local-none`, `local/004-ws-local-lg-disk`, `local/005-ws-local-lg-sp`, `local/006-ws-local-lg-aliked`, `local/009-gzgc-local-none`, `local/010-gzgc-local-lg-disk`, `local/011-gzgc-local-lg-sp`, `local/012-gzgc-local-lg-aliked`).
