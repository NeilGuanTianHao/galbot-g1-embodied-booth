#!/usr/bin/env bash
# Compile to a temporary object only. Never link or launch vendor code.
set -euo pipefail
cd "$(dirname "$0")/../../../vendor/GalbotSDK"
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
inc=galbot_sdk/linux-x86_64-gcc940/include
g++ -std=c++17 -I"$inc" -I"$inc/galbot_sdk" -I"$inc/eigen3" -I"$inc/pcl-1.13" \
    -c examples/g1/cpp/galbot_robot/src/get_device_information_example.cpp -o "$tmp/info.o"
readelf -h "$tmp/info.o" | grep -E 'Type:|Machine:'
python3 - <<'PY'
import ast
from pathlib import Path
path = Path("examples/g1/python/galbot_robot/get_device_information.py")
ast.parse(path.read_text())
print("Python syntax OK, no import or initialization")
PY
