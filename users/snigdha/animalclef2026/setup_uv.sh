#!/usr/bin/env bash
set -euo pipefail

# Minimal UV setup helper for this project. Adjust Python version as needed.
# Usage: source setup_uv.sh && uv create ...

export UV_PROJECT_ENVIRONMENT=${UV_PROJECT_ENVIRONMENT:-$HOME/scratch/animalclef-2026/.venv}
export UV_LINK_MODE=${UV_LINK_MODE:-copy}

echo "UV project env: $UV_PROJECT_ENVIRONMENT"
echo "UV link mode: $UV_LINK_MODE"

cat <<'EOF'
Recommended sequence (run interactively):

export UV_PROJECT_ENVIRONMENT=~/scratch/animalclef-2026/.venv
export UV_LINK_MODE=copy
uv create --python=3.10 --path "$UV_PROJECT_ENVIRONMENT"
uv shell --path "$UV_PROJECT_ENVIRONMENT"
pip install -r requirements.txt
EOF

echo "setup_uv.sh: printed recommended UV commands above. Run them manually on your shell or inside a job script."
