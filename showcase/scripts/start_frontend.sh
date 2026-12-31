#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export PATH="$PWD/.tools/node/bin:$PATH"
mkdir -p data/runtime
exec 9>data/runtime/frontend.lock
flock -n 9 || exit 1
echo $$ > data/runtime/frontend.pid
cd frontend
exec node node_modules/vite/bin/vite.js --host 127.0.0.1
