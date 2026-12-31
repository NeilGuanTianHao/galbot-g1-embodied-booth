#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
stop_local_service(){
 local file="data/runtime/$1.pid" pid
 [[ -f "$file" ]] || return 0
 read -r pid < "$file"
 [[ "$pid" =~ ^[0-9]+$ && -f /proc/$pid/cmdline ]] || return 0
 [[ "$(readlink "/proc/$pid/cwd")" == "$PWD$2" ]] || return 0
 grep -aqF -- "$3" "/proc/$pid/cmdline" || return 0
 kill -TERM "$pid"
}
if [[ "${SHOWCASE_PORT:-8765}" == 8766 ]]; then
 stop_local_service backend-8766 "" app.main:create_app
else
 stop_local_service backend-8765 "" app.main:create_app
 stop_local_service frontend /frontend node_modules/vite/bin/vite.js
fi
