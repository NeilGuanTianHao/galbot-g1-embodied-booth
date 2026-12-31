#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export ROBOT_MODE="${ROBOT_MODE-mock}"
[[ "$ROBOT_MODE" == mock ]] || { echo 'Only ROBOT_MODE=mock is supported' >&2; exit 2; }
mkdir -p data/runtime
port="${SHOWCASE_PORT:-8765}"
[[ "$port" == 8765 || "$port" == 8766 ]] || exit 2
exec 9>"data/runtime/backend-$port.lock"
flock -n 9 || { echo "Backend already running"; exit 1; }
echo $$ > "data/runtime/backend-$port.pid"
exec .venv/bin/python -m uvicorn app.main:create_app --factory --host 127.0.0.1 --port "$port" --no-access-log
