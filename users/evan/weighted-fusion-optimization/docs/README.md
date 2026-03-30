# Workspace Docs

This directory is the local documentation and research-memory area for `users/evan/weighted-fusion-optimization`.

## Purpose

Use this tree for workspace-local research memory:

- `references/`: useful external papers, articles, documentation, and deep-research notes
- `concepts/working-knowledge.md`: the shared "what we currently know" record
- species or strategy notes such as `animalclef2026_species_overview.md`
- `ops/`: operational docs such as job monitoring, status-file contracts, watcher usage, and automatic Codex post-run review
- `_templates/`: local templates for references and working-knowledge updates

When working inside this workspace, prefer saving docs here instead of the repo-root `docs/` tree unless the user asks for repo-wide documentation.

## Structure

```text
docs/
├── README.md
├── animalclef2026_species_overview.md
├── concepts/
│   └── working-knowledge.md
├── ops/
│   └── job-monitoring.md
├── references/
│   ├── literature/
│   └── deep-research/
└── _templates/
    ├── reference.md
    └── working-knowledge-entry.md
```

## Update Rules

- Only update `concepts/working-knowledge.md` from completed, artifact-backed experiment results.
- Use ARI as the primary competition metric when summarizing results.
- Mark older conclusions `stale` or `invalidated` when pipeline changes or stronger evidence supersedes them.
- Keep the species-level current-best table current when a new result changes the default recommendation.
- Save useful external papers, documentation, or deep-research outputs as markdown files under `references/` so they remain part of the local workspace memory.
- When an experiment result changes a default choice, update both the experiment `results.md` and `concepts/working-knowledge.md` in the same task.
- Use `ops/job-monitoring.md` as the operational source of truth for `_status/` files, watcher behavior, and automatic Codex CLI post-run review.
