Review the finished experiment rigorously for ARI-first decision-making.

Process:
- Read `_status/review_bundle.json` first.
- Then read `_status/final.json`, `summary.json`, and `experiment_registry.jsonl`.
- Only open logs if `_status/review_bundle.json` reports suspicious signals or missing artifacts.

Output:
- State whether the run appears valid for decision-making.
- Surface pipeline or artifact issues first.
- Summarize the ARI outcome and comparison target implications.
- Recommend whether the result should change current best-known guidance.
