# Anthony's Workspace

## Python Environment

A shared virtual environment is symlinked at `users/anthony/.venv`, pointing to
`~/scratch/animalclef-2026/.venv-anthony` (on scratch to avoid home quota).

For ad-hoc scripts and interactive work, use this venv:

```bash
# Run a script
.venv/bin/python script.py

# Install a package
uv pip install --python .venv/bin/python <package>
```

For experiment-specific work (sbatch jobs), each experiment manages its own
ephemeral venv via `UV_PROJECT_ENVIRONMENT` set to `$TMPDIR` on the compute node.
Do not modify the shared venv for experiment dependencies.

## uv conventions

- Use `uv venv` to create virtual environments (always on scratch, never home).
- Use `uv pip install --python <path>` to install into a specific venv.
- Use `uv sync` inside experiment directories to install from `pyproject.toml`.
- Set `UV_LINK_MODE=copy` in sbatch scripts (required on PACE networked filesystems).
