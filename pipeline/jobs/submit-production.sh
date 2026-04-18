#!/bin/bash
set -euo pipefail

WAIT=0
FRESH=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --wait)
            WAIT=1
            shift
            ;;
        --fresh)
            FRESH=1
            shift
            ;;
        *)
            echo "Usage: bash jobs/submit-production.sh [--wait] [--fresh]" >&2
            exit 1
            ;;
    esac
done

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PIPELINE_DIR="${REPO_ROOT}/pipeline"
cd "$PIPELINE_DIR"

DATA_DIR="${DATA_DIR:-$(realpath ~/scratch/animalclef-2026/data/animal-clef-2026)}"
ARTIFACTS_DIR="${ARTIFACTS_DIR:-$(realpath ~/scratch/animalclef-2026/artifacts/pipeline)}"
CONFIG_PATH="${CONFIG_PATH:-$(realpath species_config.yaml)}"
JOB_SUMMARY_DIR="${JOB_SUMMARY_DIR:-${ARTIFACTS_DIR}/job_summaries}"
SPECIES=(LynxID2025 SalamanderID2025 SeaTurtleID2022 TexasHornedLizards)

mkdir -p "$ARTIFACTS_DIR" "$JOB_SUMMARY_DIR"

if [[ "$FRESH" == "1" ]]; then
    echo "Clearing prior production artifacts under $ARTIFACTS_DIR"
    rm -rf \
        "$ARTIFACTS_DIR/pair_model" \
        "$ARTIFACTS_DIR/LynxID2025" \
        "$ARTIFACTS_DIR/SalamanderID2025" \
        "$ARTIFACTS_DIR/SeaTurtleID2022" \
        "$ARTIFACTS_DIR/TexasHornedLizards" \
        "$ARTIFACTS_DIR/submission.csv" \
        "$JOB_SUMMARY_DIR"
    mkdir -p "$ARTIFACTS_DIR" "$JOB_SUMMARY_DIR"
fi

echo "Production DAG:"
echo "  FitPairModel"
for sp in "${SPECIES[@]}"; do
    echo "    -> ${sp}"
done
echo "         -> MergeSubmission"
echo ""
echo "Data dir:   $DATA_DIR"
echo "Artifacts:  $ARTIFACTS_DIR"
echo "Config:     $CONFIG_PATH"
echo "Summaries:  $JOB_SUMMARY_DIR"
echo ""

export DATA_DIR ARTIFACTS_DIR CONFIG_PATH JOB_SUMMARY_DIR

PAIR_JOB=$(sbatch --parsable --export=ALL jobs/run-pair-model.sbatch)

declare -a SPECIES_JOBS=()
for sp in "${SPECIES[@]}"; do
    jid=$(sbatch --parsable --dependency="afterok:${PAIR_JOB}" --export=ALL --job-name="ac-${sp}" jobs/run-species.sbatch "$sp")
    SPECIES_JOBS+=("$jid")
done

SPECIES_DEP=$(IFS=:; echo "${SPECIES_JOBS[*]}")
MERGE_JOB=$(sbatch --parsable --dependency="afterok:${SPECIES_DEP}" --export=ALL jobs/run-merge.sbatch)

# Write a JSON manifest of submitted SLURM job IDs for tracking/verification.
# Inline Python because the values are dynamic (job IDs from sbatch above).
python - <<PY
import json
from pathlib import Path
Path(r"${JOB_SUMMARY_DIR}").mkdir(parents=True, exist_ok=True)
payload = {
    "data_root": r"${DATA_DIR}",
    "artifact_root": r"${ARTIFACTS_DIR}",
    "config_path": r"${CONFIG_PATH}",
    "pair_model_job": r"${PAIR_JOB}",
    "species_jobs": {
        "LynxID2025": r"${SPECIES_JOBS[0]}",
        "SalamanderID2025": r"${SPECIES_JOBS[1]}",
        "SeaTurtleID2022": r"${SPECIES_JOBS[2]}",
        "TexasHornedLizards": r"${SPECIES_JOBS[3]}",
    },
    "merge_job": r"${MERGE_JOB}",
}
with open(Path(r"${JOB_SUMMARY_DIR}") / "production.jobs.json", "w") as f:
    json.dump(payload, f, indent=2, sort_keys=True)
PY

echo "Submitted jobs:"
echo "  pair-model: ${PAIR_JOB}"
for i in "${!SPECIES[@]}"; do
    echo "  species ${SPECIES[$i]}: ${SPECIES_JOBS[$i]}"
done
echo "  merge: ${MERGE_JOB}"
echo ""
echo "Track with: sacct -j ${PAIR_JOB},${SPECIES_JOBS[*]},${MERGE_JOB} --format=JobIDRaw,JobName,State,Elapsed,ExitCode"

wait_for_job() {
    local job_id="$1"
    local state=""
    while true; do
        state=$(sacct -X -n -j "$job_id" -o State | awk 'NF {print $1; exit}')
        case "$state" in
            COMPLETED)
                return 0
                ;;
            FAILED|CANCELLED|TIMEOUT|OUT_OF_MEMORY|BOOT_FAIL|NODE_FAIL|PREEMPTED)
                echo "Job $job_id finished with state: $state" >&2
                return 1
                ;;
            "")
                ;;
            *)
                ;;
        esac
        sleep 15
    done
}

if [[ "$WAIT" == "1" ]]; then
    echo ""
    echo "Waiting for merge job ${MERGE_JOB} ..."
    wait_for_job "$MERGE_JOB"

    python - <<PY
import json
import subprocess
from pathlib import Path

summary_dir = Path(r"${JOB_SUMMARY_DIR}")
job_ids = {
    "pair_model": r"${PAIR_JOB}",
    "LynxID2025": r"${SPECIES_JOBS[0]}",
    "SalamanderID2025": r"${SPECIES_JOBS[1]}",
    "SeaTurtleID2022": r"${SPECIES_JOBS[2]}",
    "TexasHornedLizards": r"${SPECIES_JOBS[3]}",
    "merge": r"${MERGE_JOB}",
}
summary_files = {
    "pair_model": summary_dir / "pair-model.summary.json",
    "LynxID2025": summary_dir / "LynxID2025.summary.json",
    "SalamanderID2025": summary_dir / "SalamanderID2025.summary.json",
    "SeaTurtleID2022": summary_dir / "SeaTurtleID2022.summary.json",
    "TexasHornedLizards": summary_dir / "TexasHornedLizards.summary.json",
    "merge": summary_dir / "merge.summary.json",
}

result = {
    "jobs": job_ids,
    "summaries": {},
    "sacct": {},
}

for name, path in summary_files.items():
    if path.exists():
        result["summaries"][name] = json.loads(path.read_text())

for name, job_id in job_ids.items():
    out = subprocess.check_output(
        ["sacct", "-X", "-n", "-j", job_id, "-o", "State,Elapsed,ExitCode"],
        text=True,
    )
    first = next((line.strip() for line in out.splitlines() if line.strip()), "")
    if first:
        parts = first.split()
        if len(parts) >= 3:
            result["sacct"][name] = {
                "state": parts[0],
                "elapsed": parts[1],
                "exit_code": parts[2],
            }

out_path = summary_dir / "production.summary.json"
out_path.write_text(json.dumps(result, indent=2, sort_keys=True))

print("\nProduction summary:")
for name in ["pair_model", "LynxID2025", "SalamanderID2025", "SeaTurtleID2022", "TexasHornedLizards", "merge"]:
    info = result["sacct"].get(name, {})
    wall = result["summaries"].get(name, {}).get("wall_s")
    label = name.replace("_", "-")
    extra = f" wall_s={wall:.2f}" if isinstance(wall, (int, float)) else ""
    print(f"  {label:18s} state={info.get('state', '?'):12s} elapsed={info.get('elapsed', '?'):>10s}{extra}")

print("\nTop timed events:")
for name, summary in result["summaries"].items():
    events = summary.get("events", [])[:5]
    if not events:
        continue
    print(f"  {name}:")
    for row in events:
        print(f"    - {row['event']}: {row['duration_s']:.2f}s")

print(f"\nWrote {out_path}")
PY
fi
