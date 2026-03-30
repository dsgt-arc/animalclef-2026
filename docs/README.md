# Research Documentation

This directory contains research knowledge, experiments, and explorations. It is separate from `openspec/`, which tracks code changes.

## Taxonomy

| Type | Location | Purpose | Leads to |
|------|----------|---------|----------|
| **Reference** | `references/` | Capture external knowledge | Concepts |
| **Concept** | `concepts/` | Explore ideas, hypotheses | Experiments |
| **Experiment** | `experiments/<id>/` | Test hypothesis, record results | OpenSpec changes (maybe) |

`docs/concepts/working-knowledge.md` is the shared living summary for "what we currently know" from experiments. Use it for best-known settings, invalidated assumptions, and conclusions that should be easy to revisit later.

## docs/ vs openspec/

| Dimension | `docs/` | `openspec/` |
|-----------|---------|-------------|
| **Purpose** | Knowledge & learning | Code changes |
| **Content** | Research, data, ideas, observations | Requirements, tasks, specs |
| **Lifecycle** | Accumulative (grows over time) | Transactional (proposal → archive) |
| **Validation** | None (exploratory) | Strict (`openspec validate`) |
| **Output** | Insights that inform decisions | Deployed code |

## Flow

```
references/               →  External knowledge comes in
       ↓
concepts/                 →  Synthesize ideas, form hypotheses
       ↓
experiments/<id>/         →  Propose method, run, record results
       ↓
openspec/changes/         →  "Based on results, change code to do Y"
```

## Directory Structure

```
docs/
├── README.md                      # This file
├── references/
│   ├── deep-research/             # Google Deep Research outputs
│   └── literature/                # Papers, articles, external sources
├── concepts/                      # Ideas, hypotheses, explorations
├── experiments/
│   └── NNN-experiment-name/       # One folder per experiment
│       ├── proposal.md            # Method (created first)
│       ├── results.md             # Observations (added when complete)
│       └── artifacts/             # Optional: logs, configs, figures
└── templates/
    ├── reference.md
    ├── concept.md
    ├── experiment-proposal.md
    └── experiment-result.md
```

## Naming Conventions

- **References**: `YYYY-MM-DD-descriptive-name.md` (date of capture)
- **Concepts**: `descriptive-name.md` (no date prefix, ideas evolve)
- **Experiments**: `NNN-descriptive-name/` folder with `proposal.md` and `results.md` inside

## Creating Documents

Use the Claude commands to create documents with guided workflows:

| Command | Purpose |
|---------|---------|
| `/docs:reference` | Capture external knowledge (papers, deep research outputs) |
| `/docs:concept` | Explore an idea or hypothesis before experimenting |
| `/docs:experiment` | Scaffold a new experiment with proposal and method |
| `/docs:result` | Record observations and analysis for a completed experiment |

Or use templates directly:

```bash
# New reference
cp docs/templates/reference.md docs/references/literature/YYYY-MM-DD-paper-name.md

# New concept
cp docs/templates/concept.md docs/concepts/my-idea.md

# New experiment
mkdir docs/experiments/001-my-experiment
cp docs/templates/experiment-proposal.md docs/experiments/001-my-experiment/proposal.md
# Later, when complete:
cp docs/templates/experiment-result.md docs/experiments/001-my-experiment/results.md
```
