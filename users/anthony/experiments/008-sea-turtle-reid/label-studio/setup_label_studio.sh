#!/bin/bash
# Setup Label Studio for turtle mask QA/correction.
#
# Run this locally (not on PACE). Prerequisites: Python 3.9+, pip.
#
# Usage:
#   # 1. Transfer tarball from PACE:
#   scp pace:~/scratch/animalclef-2026/artifacts/turtle-enhanced-512/../label-studio-export.tar.gz .
#
#   # 2. Run setup:
#   bash setup_label_studio.sh label-studio-export.tar.gz
#
#   # 3. Open http://localhost:8080 in browser
#   #    Default credentials: admin@localhost / admin
#
# To export corrected masks after labeling:
#   # In Label Studio UI: Project → Export → JSON
#   # Or via API:
#   curl -H "Authorization: Token YOUR_TOKEN" \
#     http://localhost:8080/api/projects/1/export?exportType=JSON \
#     -o corrected_masks.json

set -euo pipefail

TARBALL="${1:?Usage: $0 <label-studio-export.tar.gz>}"
WORKDIR="$(pwd)/turtle-mask-qa"
LS_DATA_DIR="$WORKDIR/data"
LS_DB_DIR="$WORKDIR/db"
PORT=8080

echo "=== Turtle Mask QA — Label Studio Setup ==="
echo ""

# Install Label Studio if needed
if ! command -v label-studio &>/dev/null; then
    echo "Installing Label Studio..."
    pip install label-studio
fi

# Create working directory
mkdir -p "$LS_DATA_DIR" "$LS_DB_DIR"

# Extract tarball
echo "Extracting $TARBALL..."
tar xzf "$TARBALL" -C "$LS_DATA_DIR"
echo "  Images: $(ls "$LS_DATA_DIR/images/" | wc -l)"
echo "  Tasks:  $(python3 -c "import json; print(len(json.load(open('$LS_DATA_DIR/tasks.json'))))")"

# Get labeling config
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
LABEL_CONFIG="$SCRIPT_DIR/labeling_config.xml"
if [ ! -f "$LABEL_CONFIG" ]; then
    echo "ERROR: labeling_config.xml not found at $LABEL_CONFIG"
    echo "Make sure you run this from the repo or copy labeling_config.xml alongside this script."
    exit 1
fi

echo ""
echo "=== Starting Label Studio ==="
echo "  Data dir: $LS_DATA_DIR"
echo "  DB dir:   $LS_DB_DIR"
echo "  Port:     $PORT"
echo ""
echo "After Label Studio starts:"
echo "  1. Create account (first-time only)"
echo "  2. Create new project: 'Turtle Mask QA'"
echo "  3. Settings → Labeling Interface → paste contents of labeling_config.xml"
echo "  4. Settings → Cloud Storage → Add Local Storage"
echo "     - Storage Type: Local files"
echo "     - Absolute local path: $LS_DATA_DIR/images"
echo "     - Toggle 'Treat every bucket object as a source file'"
echo "  5. Import tasks: upload $LS_DATA_DIR/tasks.json"
echo "  6. Start labeling! Outliers (low/high coverage) appear first."
echo ""
echo "Keyboard shortcuts:"
echo "  a = mark as 'good' (accept mask)"
echo "  x = mark as 'bad' (then redraw with brush tool)"
echo "  Ctrl+Enter = submit annotation"
echo ""

export LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true
export LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT="$LS_DATA_DIR"
export LABEL_STUDIO_BASE_DATA_DIR="$LS_DB_DIR"

label-studio start --port "$PORT"
