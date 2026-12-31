#!/usr/bin/env bash
set -euo pipefail
BUNDLE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
echo "================================================================"
echo "  Galbot G1 Linux 服务器环境初始化"
echo "  部署目录: ${BUNDLE_ROOT}"
echo "================================================================"

if command -v uv >/dev/null 2>&1; then
  echo "[1/3] 使用 uv 创建 Linux 虚拟环境 ${BUNDLE_ROOT}/.venv ..."
  rm -rf "${BUNDLE_ROOT}/.venv"
  uv venv --python python3 "${BUNDLE_ROOT}/.venv"
  echo "[2/3] 使用 uv 安装核心依赖 (requirements-all.txt)..."
  uv pip install --python "${BUNDLE_ROOT}/.venv/bin/python" -r "${BUNDLE_ROOT}/requirements-all.txt" -i https://pypi.tuna.tsinghua.edu.cn/simple
else
  PY_BIN="${PY_BIN:-python3}"
  if [[ ! -x "${BUNDLE_ROOT}/.venv/bin/python" ]]; then
    echo "[1/3] 创建 Linux 虚拟环境 ${BUNDLE_ROOT}/.venv ..."
    "$PY_BIN" -m venv "${BUNDLE_ROOT}/.venv"
  fi
  echo "[2/3] 安装核心依赖 (requirements-all.txt)..."
  "${BUNDLE_ROOT}/.venv/bin/python" -m pip install -r "${BUNDLE_ROOT}/requirements-all.txt" -i https://pypi.tuna.tsinghua.edu.cn/simple
fi

echo "[3/3] 校验封装完整性..."
"${BUNDLE_ROOT}/.venv/bin/python" -u "${BUNDLE_ROOT}/scripts/verify_bundle_integrity.py" --quick-net || true
echo "[OK] Linux 虚拟环境初始化完成！"
