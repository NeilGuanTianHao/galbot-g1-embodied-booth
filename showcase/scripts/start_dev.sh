#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
[[ "${ROBOT_MODE-mock}" == mock ]] || exit 2
mkdir -p data/runtime
bash scripts/start_backend.sh >data/runtime/backend.log 2>&1 &
backend=$!
bash scripts/start_frontend.sh >data/runtime/frontend.log 2>&1 &
frontend=$!
trap 'kill "$backend" "$frontend" 2>/dev/null || true' EXIT
echo "Mock console http://127.0.0.1:5173/operator"
wait -n "$backend" "$frontend"
