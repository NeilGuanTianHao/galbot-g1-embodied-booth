#!/usr/bin/env bash
set -e
mkdir -p /data2/g1-voice-37/logs

# 1. Ensure AgiBot (智元) SenseVoiceSmall + Streaming Paraformer (:18765) & CosyVoice-300M-SFT (:18093)
if [ -x /data2/g1-x2-lab/manage.sh ]; then
  /data2/g1-x2-lab/manage.sh start >/dev/null 2>&1 || true
fi

# 2. LAN Voice Bridge on :8013 -> AgiBot SenseVoiceSmall / Paraformer-Stream / CosyVoice-300M-SFT
if curl -sf http://127.0.0.1:8013/health | grep -q '"agibot_x2"'; then
  echo "AGIBOT_VOICE_BRIDGE_8013_READY"
else
  pkill -f '[s]ensevoice_asr_service:app' 2>/dev/null || true
  pkill -f '[a]gibot_voice_bridge_37:app' 2>/dev/null || true
  sleep 0.5
  cd /data2/g1-voice-37
  nohup /data2/g1-voice-37/asr-venv/bin/python -m uvicorn agibot_voice_bridge_37:app \
    --host 0.0.0.0 --port 8013 --no-access-log --workers 1 \
    >/data2/g1-voice-37/logs/agibot_bridge_8013.log 2>&1 </dev/null &
  echo "AGIBOT_VOICE_BRIDGE_8013_STARTING"
fi

# 3. GPU 1: vLLM Qwen2.5-14B-Instruct with Prefix Caching (:8011, behind AgiBot llm_proxy :18092)
if curl -sf http://127.0.0.1:8011/v1/models | grep -q 'Qwen/Qwen2.5-14B-Instruct'; then
  echo "VLLM_8011_READY"
else
  pkill -f '[q]wen_llm_service:app' 2>/dev/null || true
  pkill -f 'vllm.*--port 8011' 2>/dev/null || true
  sleep 1
  C_INCLUDE_PATH=/data2/qwen38-flash-next/pydev/usr/include/python3.12:/data2/qwen38-flash-next/pydev/usr/include CPLUS_INCLUDE_PATH=/data2/qwen38-flash-next/pydev/usr/include/python3.12:/data2/qwen38-flash-next/pydev/usr/include CUDA_VISIBLE_DEVICES=1 nohup /root/qwen4/venv/bin/vllm serve \
    /data2/g1-voice-37/modelscope_cache/models/Qwen--Qwen2.5-14B-Instruct/snapshots/master \
    --served-model-name Qwen/Qwen2.5-14B-Instruct \
    --host 0.0.0.0 --port 8011 \
    --dtype bfloat16 \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.55 \
    --enable-prefix-caching \
    --disable-log-requests \
    >/data2/g1-voice-37/logs/vllm_8011.log 2>&1 </dev/null &
  echo "VLLM_8011_STARTING"
fi
