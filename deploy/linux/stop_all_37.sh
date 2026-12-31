#!/usr/bin/env bash
set -euo pipefail
BUNDLE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
echo "[STOP] 正在停止 G1 展台平台服务 (:8765 / :8788 / :18114 / :7875 代理)..."
pkill -f "uvicorn app.main:create_app.*8765" 2>/dev/null || true
pkill -f "${BUNDLE_ROOT}/voice/pc_mic_robot_speaker.py" 2>/dev/null || true
pkill -f "127.0.0.1:18114:127.0.0.1:18104" 2>/dev/null || true
pkill -f "${BUNDLE_ROOT}/linux/dm05_uds_proxy.py" 2>/dev/null || true
sleep 0.8
echo "[OK] 已停止（保留 GPU 37 的 SAM3/智元语音/vLLM 及 DM05Lab 训练容器不受影响）。"
