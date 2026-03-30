#!/bin/bash
#SBATCH -J ac26-mat01-compare
#SBATCH -A animalsclef
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH -t 00:30:00
#SBATCH -p b.q
#SBATCH -o /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/002-cross-species-pair-benchmark-bakeoff/slurm-compare-%j.out
#SBATCH -e /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/002-cross-species-pair-benchmark-bakeoff/slurm-compare-%j.err

set -euxo pipefail

cd /mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization

AC_SCRATCH_ROOT="${SCRATCH:-$HOME/scratch}"
AC_RUNTIME_ROOT="${AC_SCRATCH_ROOT}/animalclef-2026/runtime"
AC_RUNTIME_DIR="${AC_RUNTIME_ROOT}/${SLURM_JOB_ID:-local}${SLURM_ARRAY_TASK_ID:+-${SLURM_ARRAY_TASK_ID}}"
AC_CACHE_ROOT="${AC_SCRATCH_ROOT}/animalclef-2026"
mkdir -p "${AC_RUNTIME_DIR}"

# Standard temp vars still need to exist so downstream tools do not fall back to the node default temp path.
export TMPDIR="${AC_RUNTIME_DIR}"
export TMP="${AC_RUNTIME_DIR}"
export TEMP="${AC_RUNTIME_DIR}"
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/.venv}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${AC_CACHE_ROOT}/.uv-cache}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$HOME/scratch/.cache}"
export UV_LINK_MODE="${UV_LINK_MODE:-clone}"
export HF_HOME="${HF_HOME:-${XDG_CACHE_HOME}/huggingface}"
export TORCH_HOME="${TORCH_HOME:-${XDG_CACHE_HOME}/torch}"
unset VIRTUAL_ENV
mkdir -p "${AC_RUNTIME_ROOT}" "${XDG_CACHE_HOME}" "${HF_HOME}" "${TORCH_HOME}" "${UV_CACHE_DIR}"

RUN_DIR="${RUN_DIR:-experiments/05-local-matching/002-cross-species-pair-benchmark-bakeoff}"
ART_DIR="${ART_DIR:-${RUN_DIR}/artifacts}"
SELECTED_VARIANTS_FILE="${SELECTED_VARIANTS_FILE:-${ART_DIR}/selected_variants.tsv}"
COMPARISON_DIR="${ART_DIR}/comparisons"
LOG_PATH="${ART_DIR}/compare-${SLURM_JOB_ID:-local}.log"
export RUN_DIR SELECTED_VARIANTS_FILE COMPARISON_DIR LOG_PATH

if [[ ! -f "${SELECTED_VARIANTS_FILE}" ]]; then
  echo "Missing selected variants file: ${SELECTED_VARIANTS_FILE}" >&2
  exit 1
fi

mkdir -p "${COMPARISON_DIR}"

python3 - <<'PY'
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

selected_variants_path = Path(os.environ["SELECTED_VARIANTS_FILE"])
run_dir = Path(os.environ["RUN_DIR"])
comparison_dir = Path(os.environ["COMPARISON_DIR"])
log_path = Path(os.environ["LOG_PATH"])
groups = defaultdict(list)

for line in selected_variants_path.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    dataset, species_slug, stage, channel_name, config_path, output_dir = line.split("\t")
    groups[(dataset, species_slug, stage)].append((channel_name, output_dir))

with log_path.open("w", encoding="utf-8") as handle:
    for (dataset, species_slug, stage), variants in sorted(groups.items()):
        args = [
            "uv",
            "run",
            "python",
            str(run_dir / "scripts" / "compare_pair_benchmark_variants.py"),
            "--dataset",
            dataset,
            "--stage",
            stage,
            "--output-json",
            str(comparison_dir / f"{species_slug}-{stage}-comparison.json"),
            "--output-md",
            str(comparison_dir / f"{species_slug}-{stage}-comparison.md"),
        ]
        for channel_name, output_dir in variants:
            args.extend(["--variant", f"{channel_name}={output_dir}"])
        handle.write(f"=== {dataset} / {stage} ===\n")
        handle.flush()
        completed = subprocess.run(args, stdout=handle, stderr=subprocess.STDOUT, text=True)
        if completed.returncode != 0:
            sys.exit(completed.returncode)

manifest = {
    "groups": [
        {
            "dataset": dataset,
            "species_slug": species_slug,
            "stage": stage,
            "variant_count": len(variants),
            "comparison_json": str(comparison_dir / f"{species_slug}-{stage}-comparison.json"),
            "comparison_md": str(comparison_dir / f"{species_slug}-{stage}-comparison.md"),
        }
        for (dataset, species_slug, stage), variants in sorted(groups.items())
    ]
}
(comparison_dir / "comparison_manifest.json").write_text(
    json.dumps(manifest, indent=2) + "\n",
    encoding="utf-8",
)
PY
