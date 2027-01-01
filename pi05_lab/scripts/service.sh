#!/bin/bash
set -euo pipefail
source /opt/pi05-g1/scripts/env.sh
case "$1" in
 web) exec "$W" -m uvicorn backend.api:app --host 127.0.0.1 --port 7860 --no-proxy-headers --timeout-graceful-shutdown 5 ;;
 worker) exec "$W" -m backend.worker ;;
esac
