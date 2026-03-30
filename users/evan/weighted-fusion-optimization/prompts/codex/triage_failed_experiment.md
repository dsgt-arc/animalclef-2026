Triage the failed or suspicious experiment run.

Process:
- Read `_status/review_bundle.json` first.
- Then read `_status/final.json` and available logs.
- Focus on the concrete failure mode, missing artifacts, stale outputs, or protocol issues.

Output:
- Identify the most likely failure point.
- State whether the artifacts are usable at all.
- Recommend the smallest next action to recover or rerun safely.
