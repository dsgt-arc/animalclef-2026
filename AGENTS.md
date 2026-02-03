<!-- OPENSPEC:START -->
# OpenSpec Instructions

These instructions are for AI assistants working in this project.

Always open `@/openspec/AGENTS.md` when the request:
- Mentions planning or proposals (words like proposal, spec, change, plan)
- Introduces new capabilities, breaking changes, architecture shifts, or big performance/security work
- Sounds ambiguous and you need the authoritative spec before coding

Use `@/openspec/AGENTS.md` to learn:
- How to create and apply change proposals
- Spec format and conventions
- Project structure and guidelines

Keep this managed block so 'openspec update' can refresh the instructions.

<!-- OPENSPEC:END -->

# Project Structure

## docs/

Research documentation separate from code changes. Use for:
- **references/**: External sources (papers, deep research outputs)
- **concepts/**: Ideas and hypotheses to explore
- **experiments/**: Proposals (methods) and results (observations)

See `docs/README.md` for templates and conventions.

## users/

Personal workspaces for notebooks, scratch work, and experiments. Each contributor has their own directory (`users/<name>/`). This keeps personal exploration separate from shared code.

## openspec/

Spec-driven development for code changes. Use OpenSpec when making changes to the codebase—not for research documentation.

## PACE Cluster Constraints

- **Home disk is limited (~20GB)**. Never create venvs, caches, or large files on the home filesystem.
- Before running `uv sync` or `uv run`, always set:
  ```bash
  export UV_PROJECT_ENVIRONMENT=~/scratch/animalclef-2026/.venv
  export UV_LINK_MODE=copy
  ```
- sbatch jobs use `UV_PROJECT_ENVIRONMENT=${TMPDIR}/${SLURM_JOB_ID}/.venv` for local NVMe — this is correct and should not be changed.
- Model caches (`HF_HOME`, `TORCH_HOME`) must point to scratch, not home.
