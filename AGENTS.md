# Project Structure

## docs/

Keep research memory local to this repository. Use `docs/` for:
- **references/**: External sources (papers, deep research outputs)
- **concepts/**: Ideas and hypotheses to explore
- **experiments/**: Proposals (methods) and results (observations)

See `docs/README.md` for templates and conventions.

## Shared Research Memory

- If you find an external source that is actually useful to the project, do not leave it only in chat.
- Save papers, articles, documentation, benchmark writeups, and deep-research outputs as markdown files under:
  - `docs/references/literature/` for papers, articles, and documentation
  - `docs/references/deep-research/` for long-form research outputs
- Use `docs/_templates/reference.md` as the starting format and include:
  - source URL or citation
  - date captured
  - why it matters to this repo
  - the main takeaways that could affect experiments or implementation
- When an experiment establishes a durable takeaway, update `docs/concepts/working-knowledge.md`.
- Treat `docs/concepts/working-knowledge.md` as the shared "what we know right now" file for statements such as:
  - which model currently works best for a species
  - which preprocessing/view setting is currently best
  - which augmentations help or hurt
  - which previous conclusions became stale after pipeline changes
- Keep each entry in that file easy to revise. Record:
  - scope (`species`, dataset, pipeline stage, or experiment track)
  - the claim in plain English
  - evidence (experiment paths and key metrics)
  - confidence/status (`current-best`, `supported`, `stale`, or `invalidated`)
  - what would trigger a re-check
- Use strong wording like "we know" only when current artifacts support it. Otherwise prefer "current best-known" or "current evidence suggests."

## Primary Objective

- The main competition goal is to improve ARI.
- AnimalCLEF 2026 should be treated as an ARI-first clustering task.
- When reviewing experiments, optimizing configs, or deciding next steps, prioritize `ari_selected` / ARI over secondary diagnostics unless the user explicitly asks for a different objective.

## users/

Personal workspaces for notebooks, scratch work, and experiments. Each contributor has their own directory (`users/<name>/`). This keeps personal exploration separate from shared code.

## PACE Cluster Constraints

- **Home disk is limited (~20GB)**. Never create venvs, caches, or large files on the home filesystem.
- Before running `uv sync` or `uv run`, always set:
  ```bash
  export UV_PROJECT_ENVIRONMENT=~/scratch/animalclef-2026/.venv
  export UV_LINK_MODE=copy
  ```
- sbatch jobs use `UV_PROJECT_ENVIRONMENT=${TMPDIR}/${SLURM_JOB_ID}/.venv` for local NVMe — this is correct and should not be changed.
- Model caches (`HF_HOME`, `TORCH_HOME`) must point to scratch, not home.
