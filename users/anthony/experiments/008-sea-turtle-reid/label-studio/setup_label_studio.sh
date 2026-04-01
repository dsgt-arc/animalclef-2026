#!/bin/bash
# Setup Label Studio for turtle mask QA/correction.
#
# Run this locally (not on PACE). Prerequisites: uv.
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
#   curl -H "Authorization: Token <token>" \
#     http://localhost:8080/api/projects/1/export?exportType=JSON \
#     -o corrected_masks.json

set -euo pipefail

TARBALL="${1:?Usage: $0 <label-studio-export.tar.gz>}"
WORKDIR="$(pwd)/turtle-mask-qa"
LS_DATA_DIR="$WORKDIR/data"
LS_DB_DIR="$WORKDIR/db"
PORT=8080
LS_URL="http://localhost:$PORT"
COOKIE_JAR=$(mktemp)

# Admin credentials — Label Studio auto-creates this user on first start
export LABEL_STUDIO_USERNAME="admin@localhost"
export LABEL_STUDIO_PASSWORD="admin"

echo "=== Turtle Mask QA — Label Studio Setup ==="
echo ""

# Install Label Studio if needed
if ! command -v label-studio &>/dev/null; then
    echo "Installing Label Studio..."
    uv tool install --python 3.12 label-studio
fi

# Create working directory
mkdir -p "$LS_DATA_DIR" "$LS_DB_DIR"

# Extract tarball (skip if already extracted)
if [ ! -d "$LS_DATA_DIR/images" ]; then
    echo "Extracting $TARBALL..."
    tar xzf "$TARBALL" -C "$LS_DATA_DIR"
else
    echo "Data already extracted, skipping."
fi
echo "  Images: $(ls "$LS_DATA_DIR/images/" | wc -l)"

# Get labeling config
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
LABEL_CONFIG="$SCRIPT_DIR/labeling_config.xml"
if [ ! -f "$LABEL_CONFIG" ]; then
    echo "ERROR: labeling_config.xml not found at $LABEL_CONFIG"
    exit 1
fi

echo ""
echo "  Data dir: $LS_DATA_DIR"
echo "  DB dir:   $LS_DB_DIR"
echo "  Port:     $PORT"

export LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true
export LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT="$LS_DATA_DIR"
export LABEL_STUDIO_BASE_DATA_DIR="$LS_DB_DIR"

# Start Label Studio in background
label-studio start --port "$PORT" &
LS_PID=$!
trap "kill $LS_PID 2>/dev/null; rm -f $COOKIE_JAR" EXIT

# Wait for Label Studio to be ready
echo "Waiting for Label Studio to start..."
for i in $(seq 1 60); do
    if curl -s "$LS_URL/health" >/dev/null 2>&1; then
        echo "  Label Studio is ready!"
        break
    fi
    if ! kill -0 "$LS_PID" 2>/dev/null; then
        echo "ERROR: Label Studio process died."
        exit 1
    fi
    sleep 2
done

# --- API setup using session cookies ---
echo ""
echo "=== Configuring project via API ==="

# Helper: authenticated curl using session cookies
api() {
    local method="$1"; shift
    local endpoint="$1"; shift
    curl -s -b "$COOKIE_JAR" -c "$COOKIE_JAR" \
        -H "X-CSRFToken: $(grep csrftoken "$COOKIE_JAR" 2>/dev/null | awk '{print $NF}')" \
        -H "Referer: $LS_URL/" \
        -X "$method" "$LS_URL$endpoint" "$@"
}

# 1. Login via session
echo "Logging in..."
# First GET to get CSRF token
curl -s -c "$COOKIE_JAR" "$LS_URL/user/login/" >/dev/null
CSRF=$(grep csrftoken "$COOKIE_JAR" | awk '{print $NF}')

LOGIN_CODE=$(curl -s -b "$COOKIE_JAR" -c "$COOKIE_JAR" \
    -X POST "$LS_URL/user/login/" \
    -H "X-CSRFToken: $CSRF" \
    -H "Referer: $LS_URL/user/login/" \
    -d "email=$LABEL_STUDIO_USERNAME&password=$LABEL_STUDIO_PASSWORD&csrfmiddlewaretoken=$CSRF" \
    -L -o /dev/null -w "%{http_code}")
echo "  Login: HTTP $LOGIN_CODE"

# Verify auth works
WHOAMI=$(api GET "/api/current-user/whoami")
USER_ID=$(echo "$WHOAMI" | grep -oP '"id":\s*\K\d+' | head -1)
if [ -z "$USER_ID" ]; then
    echo "ERROR: Auth failed. Response: $WHOAMI"
    echo "Label Studio is running at $LS_URL — configure manually."
    trap - EXIT
    wait "$LS_PID"
    exit 1
fi
echo "  Authenticated as user $USER_ID"

# 2. Check if project already exists
EXISTING=$(api GET "/api/projects/" | grep -oP '"id":\s*\K\d+' | head -1 || true)
if [ -n "$EXISTING" ]; then
    echo "  Project already exists (id=$EXISTING), skipping creation."
    PROJECT_ID="$EXISTING"
else
    # Create project with labeling config
    echo "Creating project 'Turtle Mask QA'..."
    PROJECT_JSON=$(uv run --no-project --python 3.12 python -c "
import json
config = open('$LABEL_CONFIG').read()
print(json.dumps({'title': 'Turtle Mask QA', 'label_config': config}))
")
    PROJECT_RESP=$(api POST "/api/projects" \
        -H "Content-Type: application/json" \
        --data-binary "$PROJECT_JSON")
    PROJECT_ID=$(echo "$PROJECT_RESP" | grep -oP '"id":\s*\K\d+' | head -1)

    if [ -z "$PROJECT_ID" ]; then
        echo "ERROR: Failed to create project. Response: $PROJECT_RESP"
        trap - EXIT
        wait "$LS_PID"
        exit 1
    fi
    echo "  Project created: id=$PROJECT_ID"
fi

# 3. Add local file storage
echo "Adding local file storage..."
STORAGE_RESP=$(api POST "/api/storages/localfiles" \
    -H "Content-Type: application/json" \
    -d "{
        \"project\": $PROJECT_ID,
        \"path\": \"$LS_DATA_DIR/images\",
        \"use_blob_urls\": true,
        \"title\": \"Local images\"
    }")
STORAGE_ID=$(echo "$STORAGE_RESP" | grep -oP '"id":\s*\K\d+' | head -1 || true)
echo "  Storage id: ${STORAGE_ID:-'(check for errors)'}"

# 4. Import tasks
echo "Importing tasks (9k+ tasks, may take a moment)..."
IMPORT_RESP=$(api POST "/api/projects/$PROJECT_ID/import" \
    -H "Content-Type: application/json" \
    -d @"$LS_DATA_DIR/tasks.json")
TASK_COUNT=$(echo "$IMPORT_RESP" | grep -oP '"task_count":\s*\K\d+' || echo "?")
echo "  Imported $TASK_COUNT tasks."

echo ""
echo "=== Setup complete ==="
echo "  URL:      $LS_URL"
echo "  Login:    $LABEL_STUDIO_USERNAME / $LABEL_STUDIO_PASSWORD"
echo "  Project:  Turtle Mask QA (id=$PROJECT_ID)"
echo ""
echo "Keyboard shortcuts:"
echo "  a = mark as 'good' (accept mask)"
echo "  x = mark as 'bad' (then redraw with brush tool)"
echo "  Ctrl+Enter = submit annotation"
echo ""

# Bring Label Studio back to foreground
trap - EXIT
rm -f "$COOKIE_JAR"
wait "$LS_PID"
