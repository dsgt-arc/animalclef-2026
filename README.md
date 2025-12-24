# animalclef-2026

Individual animal re-identification for the AnimalCLEF 2026 competition.

## Approach

Two-stage retrieval system:
1. **Global embeddings** (KNN) to narrow candidates
2. **Point matching geometry** for precise re-ID

Key techniques:
- Distill point matchers (LightGlue → Point Mixers) for 10-100x efficiency
- Semi-supervised labeling for domain-specific fine-tuning (salamanders, turtles, lynx)

## Repository Structure

```
├── docs/                   # Research documentation
│   ├── references/         # External sources (papers, deep research)
│   ├── concepts/           # Ideas and hypotheses
│   ├── experiments/        # Experiment proposals and results
│   └── templates/          # Document templates
├── openspec/               # Spec-driven development (code changes)
│   ├── specs/              # What IS built
│   └── changes/            # What SHOULD change
├── users/                  # Personal workspaces and notebooks
│   └── <name>/
└── src/                    # Source code (TBD)
```

## Workflow

- **Research** → `docs/` (references, concepts, experiments)
- **Code changes** → `openspec/` (proposals, specs, tasks)
- **Personal work** → `users/<name>/`

See `docs/README.md` for research documentation conventions.
