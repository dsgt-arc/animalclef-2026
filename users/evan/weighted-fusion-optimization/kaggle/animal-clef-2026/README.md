# AnimalCLEF 2026 Kaggle Tracking

This directory stores competition-ready submission files and concise notes for public leaderboard probes.

## Layout

- `submissions/<date-batch>/`: merged CSVs and batch-level notes for one submission wave

## Submission Log

| Date | Batch | Submission | Source swap | Public LB | Delta |
|------|-------|------------|-------------|----------:|------:|
| 2026-03-19 | `2026-03-19-sal27-salamander-swap` | `baseline-megadescriptor-plus-sal27-rd1024` | replace only `SalamanderID2025` rows in `001-baseline-megadescriptor` with `SAL-27` winner | `0.23253` | `+0.09983` vs `0.13270` |
| 2026-03-19 | `2026-03-19-sal27-salamander-swap` | `legacy-best-b300-plus-sal27-rd1024` | replace only `SalamanderID2025` rows in legacy best-b300 submission with `SAL-27` winner | `0.37995` | `+0.02844` vs `0.35151` |
| 2026-03-19 | `2026-03-19-sal27-salamander-swap` | `legacy-best-b300-plus-sal27-powell` | replace only `SalamanderID2025` rows in legacy best-b300 submission with `SAL-27` Powell variant | `0.37579` | `+0.02428` vs `0.35151` |

## Current Best In This Directory

- Best public score tracked here: `0.37995`
- File: `submissions/2026-03-19-sal27-salamander-swap/legacy-best-b300-plus-sal27-rd1024/submission.csv`
- Kaggle description: `best-b300 + SAL27 salamander rd1024-sparse (2026-03-19)`
