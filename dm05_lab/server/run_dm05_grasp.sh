#!/usr/bin/env bash
# DM0.5-G1 一键执行抓取脚本 (运行在 192.168.31.37)
set -euo pipefail

RUN_ID="${DM05_RUN_ID:-e264e643f2774b4382c7758da15dcdce}"
STEP="${DM05_STEP:-2000}"
GPU="${DM05_GPU:-0}"
PORT="${DM05_PORT:-7891}"
ROBOT_IP="${G1_ROBOT_IP:-192.168.1.88}"

# 1. 确保对应 RUN_ID + STEP 的 DM0.5 推理服务已启动（切换步数时自动重建容器）
/data2/dm05-lab/start_dm05_policy.sh start --run "${RUN_ID}" --step "${STEP}" --gpu "${GPU}" --port "${PORT}"

# 2. 快速预检 G1 机器人直连网络
if ! ping -c 1 -W 2 "${ROBOT_IP}" >/dev/null 2>&1; then
  echo "" >&2
  echo "[错误] 无法连通 G1 机器人 (${ROBOT_IP})！" >&2
  echo "  请确认机器人已开机且直连网线 (enx9c69d396cc37 / 192.168.1.99) 已插好。" >&2
  exit 2
fi

# 3. 加载 Galbot SDK 环境并启动闭环抓取执行器
set +u
source /opt/galbot/galbot_sdk/linux-x86_64-gcc940/setup.sh
set -u
export PYTHONDONTWRITEBYTECODE=1

exec /opt/ebp-server/.venv/bin/python -u /data2/dm05-lab/dm05_grasp_exec.py \
  --url "http://127.0.0.1:${PORT}/v1/infer" \
  "$@"
