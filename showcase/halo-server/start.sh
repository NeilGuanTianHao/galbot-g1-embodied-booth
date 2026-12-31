#!/bin/bash
set -eu
cd /opt/halo-v2
if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ];then echo 'GPU occupied, inspect before starting';exit 1;fi
systemd-run --unit halo-qwen --setenv=VLLM_USE_RUST_FRONTEND=1 /root/qwen4/serve.sh halo --kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8 --engram-config.cpu_offload false --max-num-seqs 8
systemd-run --unit halo-tts --working-directory=/opt/qwen3-tts-local --setenv=CUDA_VISIBLE_DEVICES=1 --setenv=HF_HUB_OFFLINE=1 /opt/qwen3-tts-local/.venv/bin/python -m uvicorn service:app --host 127.0.0.1 --port 18103
systemd-run --unit halo-bridge --working-directory=/opt/halo-v2 /root/qwen4/venv/bin/python -m uvicorn bridge:app --host 127.0.0.1 --port 18100
