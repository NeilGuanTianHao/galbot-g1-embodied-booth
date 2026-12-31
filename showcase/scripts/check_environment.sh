#!/usr/bin/env bash
# Only the project, local system and loopback are accessed.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$(cd ../.. && pwd)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
echo "WSL | $(uname -r) | $(whoami) | $PWD"
grep -qi microsoft-standard-WSL2 /proc/sys/kernel/osrelease
. /etc/os-release
echo "$PRETTY_NAME"
[[ "$ID" = ubuntu && "$VERSION_ID" = 22.04 ]]
wslinfo --networking-mode
ip -br -4 addr
ip -4 route
df -h /
free -h
nproc
for t in python3 pip3 git gcc g++ cmake make pkg-config curl wget; do
    command -v "$t"
    "$t" --version | sed -n '1p'
done
unzip -v | sed -n '1p'
test -s /etc/ssl/certs/ca-certificates.crt
test -f "$(python3 -c 'import sysconfig;print(sysconfig.get_path("include"))')/Python.h"
cmake -S . -B "$tmp/build" > "$tmp/config.log" || { cat "$tmp/config.log"; exit 1; }
cmake --build "$tmp/build" -j2
"$tmp/build/smoke"
ldd "$tmp/build/smoke"
git rev-parse --show-toplevel
git status --short
echo "Commits: $(git rev-list --all --count)"
echo "Index entries: $(git ls-files | wc -l)"
test -z "$(git remote)"
git check-ignore .env .venv/bin/python local.key
if git ls-files | grep -Eq '(^|/)(\.env$|\.venv/|.*\.(key|pem|pfx)$)'; then exit 1; fi
/usr/lib/wsl/lib/nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python3 - <<'PY'
import ctypes as c
d = c.CDLL("libcuda.so.1")
n = c.c_int()
if d.cuInit(0) or d.cuDeviceGetCount(c.byref(n)) or n.value < 1:
    raise SystemExit("CUDA driver unavailable")
print("CUDA devices:", n.value)
PY
py=.venv/bin/python
"$py" -c 'import sys;print(sys.executable);sys.exit(sys.prefix==sys.base_prefix)'
"$py" -m pip check
"$py" -m pip list --format=freeze --disable-pip-version-check
export ROBOT_MODE=mock PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
"$py" -m pytest -q
"$py" -m app
"$py" scripts/check_docs.py "$root/vendor/GalbotSDK"
test -s README.md && test -s AGENTS.md || exit 1
echo 'Local checks completed. Field SDK, platforms and IDE require separate evidence.'
