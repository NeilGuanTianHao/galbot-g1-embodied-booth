#!/usr/bin/env bash
set -euo pipefail
BUNDLE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${BUNDLE_ROOT}/.venv/bin/python"
LOG_DIR="${BUNDLE_ROOT}/logs"
mkdir -p "${LOG_DIR}"

export G1_BUNDLE_ROOT="${BUNDLE_ROOT}"
export G1_SHOWCASE_DIR="${BUNDLE_ROOT}/showcase"
export G1_VOICE_DIR="${BUNDLE_ROOT}/voice"
export G1_SCRIPTS_DIR="${BUNDLE_ROOT}/scripts"
export G1_DM05_DIR="${BUNDLE_ROOT}/dm05_lab"
export VOICE_SCRIPT_PATH="${BUNDLE_ROOT}/voice/pc_mic_robot_speaker.py"
export G1_ROBOT_IP="${G1_ROBOT_IP:-192.168.31.167}"
export G1_ROBOT_USER="${G1_ROBOT_USER:-galbot}"
export G1_ROBOT_HOST="${G1_ROBOT_USER}@${G1_ROBOT_IP}"
export G1_GPU_IP="${G1_GPU_IP:-192.168.31.37}"
export G1_GPU_USER="${G1_GPU_USER:-root}"
export G1_GPU_HOST="${G1_GPU_USER}@${G1_GPU_IP}"
export G1_VIDEO_PORT="${G1_VIDEO_PORT:-18114}"
export G1_REMOTE_VIDEO_PORT="${G1_REMOTE_VIDEO_PORT:-18104}"
export G1_VIDEO_WS_URL="ws://127.0.0.1:${G1_VIDEO_PORT}/g1"
export SHOWCASE_ALLOW_LAN=1
export ROBOT_MODE=mock
export PYTHONUTF8=1
export XIAOGAI_ROBOT_HOST="${G1_ROBOT_HOST}"
export XIAOGAI_ROBOT_IP="${G1_ROBOT_IP}"
export XIAOGAI_QWEN_URL="http://127.0.0.1:8011"
export XIAOGAI_ASR_URL="http://127.0.0.1:8013"
export XIAOGAI_TTS_URL="http://127.0.0.1:8013"
export AGIBOT_VOICE_BRIDGE_URL="http://127.0.0.1:8013"
export HALO_BASE="http://127.0.0.1:8765"
export VOICE_BACKEND_URL="http://127.0.0.1:8788"

if [[ ! -x "${PY}" ]]; then
  bash "${BUNDLE_ROOT}/linux/setup_linux_37.sh"
fi

echo "================================================================"
echo "  Galbot G1 三大平台一键启动 (192.168.31.37)"
echo "================================================================"

echo "[1/5] 校验 GPU 37 基础 AI 服务 (DM05Lab / SAM3 / 智元语音 / vLLM)..."
bash /data2/dm05-lab/app/launch.sh || echo "  [WARN] DM05Lab launch.sh 返回非零"
bash /home/user/sam3-deploy/ensure_sam3_server.sh >/dev/null 2>&1 || echo "  [WARN] SAM3 探活告警"
bash /data2/g1-voice-37/ensure_voice_37.sh >/dev/null 2>&1 || echo "  [WARN] 智元语音探活告警"

echo "[2/5] 确保 DM05Lab 本机访问代理 (127.0.0.1:7875 -> /data2/dm05-lab/runs/lab.sock)..."
if ! ss -tln | grep -q '127.0.0.1:7875 '; then
  setsid -f "${PY}" -u "${BUNDLE_ROOT}/linux/dm05_uds_proxy.py" </dev/null >"${LOG_DIR}/dm05_proxy.log" 2>&1
  sleep 1
fi

echo "[3/5] 恢复机器人 167 三路视频服务并建立本地转发隧道 (127.0.0.1:${G1_VIDEO_PORT} -> 167:18104)..."
"${PY}" -u "${BUNDLE_ROOT}/scripts/g1_recover_video.py" || echo "  [WARN] 机器人 167 视频隧道未就绪（请检查机器人是否开机）"

echo "[4/5] 启动小盖语音后端 (:8788)..."
pkill -f "${BUNDLE_ROOT}/voice/pc_mic_robot_speaker.py" 2>/dev/null || true
sleep 0.5
(cd "${G1_VOICE_DIR}" && setsid -f "${PY}" -u "${VOICE_SCRIPT_PATH}" </dev/null >"${LOG_DIR}/voice_8788.log" 2>&1)

echo "[5/5] 启动 G1 操作台 / 观众展示屏 / 脚本总控台 (:8765)..."
pkill -f "uvicorn app.main:create_app.*8765" 2>/dev/null || true
sleep 0.5
(cd "${G1_SHOWCASE_DIR}" && setsid -f "${PY}" -m uvicorn app.main:create_app --factory --host 0.0.0.0 --port 8765 --no-access-log </dev/null >"${LOG_DIR}/showcase_8765.log" 2>&1)

sleep 2
bash "${BUNDLE_ROOT}/linux/status_37.sh"
