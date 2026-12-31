#!/usr/bin/env bash
set -euo pipefail
echo "================ Galbot G1 三大平台状态 (192.168.31.37) ================"
printf "  %-28s : %s\n" "DM05Lab (:7875 代理)" "$(curl -sf --max-time 2 http://127.0.0.1:7875/api/v1/system >/dev/null && echo 'ONLINE (http://127.0.0.1:7875/)' || echo 'OFFLINE')"
printf "  %-28s : %s\n" "G1 操作台 & 观众屏 (:8765)" "$(curl -sf --max-time 2 http://127.0.0.1:8765/api/v1/health >/dev/null && echo 'ONLINE (http://192.168.31.37:8765/operator)' || echo 'OFFLINE')"
printf "  %-28s : %s\n" "脚本总控台 (:8765/scripts)" "$(curl -sf --max-time 2 http://127.0.0.1:8765/api/v1/scripts/audit >/dev/null && echo 'ONLINE (http://192.168.31.37:8765/scripts)' || echo 'OFFLINE')"
printf "  %-28s : %s\n" "小盖语音后端 (:8788)" "$(curl -sf --max-time 2 http://127.0.0.1:8788/api/state >/dev/null && echo 'ONLINE (http://192.168.31.37:8788/)' || echo 'OFFLINE')"
printf "  %-28s : %s\n" "167 视频隧道 (:18114)" "$(ss -tln | grep -q '127.0.0.1:18114 ' && echo 'ONLINE (relay -> /ws/v1/g1video)' || echo 'OFFLINE')"
printf "  %-28s : %s\n" "SAM 3 视觉 (:8001)" "$(curl -sf --max-time 2 http://127.0.0.1:8001/health >/dev/null && echo 'ONLINE' || echo 'OFFLINE')"
printf "  %-28s : %s\n" "智元语音网关 (:8013)" "$(curl -sf --max-time 2 http://127.0.0.1:8013/health >/dev/null && echo 'ONLINE' || echo 'OFFLINE')"
printf "  %-28s : %s\n" "vLLM Qwen2.5-14B (:8011)" "$(curl -sf --max-time 2 http://127.0.0.1:8011/v1/models >/dev/null && echo 'ONLINE' || echo 'OFFLINE')"
printf "  %-28s : %s\n" "机器人 167 迎宾 (:8799)" "$(curl -sf --max-time 2 http://192.168.31.167:8799/status >/dev/null && echo 'ONLINE' || echo 'OFFLINE/SLEEP')"
echo "========================================================================"
