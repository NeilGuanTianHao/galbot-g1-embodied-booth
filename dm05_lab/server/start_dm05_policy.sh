#!/usr/bin/env bash
# DM0.5-G1 训练策略一键启动脚本 (运行在 192.168.31.37)
# 用法:
#   ./start_dm05_policy.sh                        # 默认: GPU 0, 端口 7891, checkpoint-14000
#   ./start_dm05_policy.sh --step 12000           # 切换 checkpoint 步数 (2000~14000)
#   ./start_dm05_policy.sh --gpu 1 --port 7892    # 指定 GPU 和端口
#   ./start_dm05_policy.sh --restart              # 强制重启容器
#   ./start_dm05_policy.sh status|stop|logs|test  # 查看状态 / 停止 / 看日志 / 冒烟测试

set -euo pipefail

ACTION="start"
RUN_ID="${DM05_RUN_ID:-eda556723d9a4886a98f4e8386461dd3}"
STEP="${DM05_STEP:-14000}"
GPU="${DM05_GPU:-0}"
PORT="${DM05_PORT:-7891}"
DIFFUSION_STEPS="${DM05_DIFFUSION_STEPS:-10}"
BACKEND="${DM05_BACKEND:-default}"
RESTART=0
CONTAINER_NAME=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    start|stop|status|logs|test)
      ACTION="$1"; shift ;;
    --step)
      STEP="$2"; shift 2 ;;
    --run)
      RUN_ID="$2"; shift 2 ;;
    --gpu)
      GPU="$2"; shift 2 ;;
    --port)
      PORT="$2"; shift 2 ;;
    --diffusion-steps)
      DIFFUSION_STEPS="$2"; shift 2 ;;
    --backend)
      BACKEND="$2"; shift 2 ;;
    --restart)
      RESTART=1; shift ;;
    -h|--help)
      sed -n '2,9p' "$0"
      exit 0 ;;
    *)
      echo "未知参数: $1" >&2
      exit 1 ;;
  esac
done

CONTAINER_NAME="dm05-policy-${PORT}"
if [[ -d "/data2/dm05-lab/runs/${RUN_ID}/step-${STEP}" ]]; then
  CKPT_DIR="/data2/dm05-lab/runs/${RUN_ID}/step-${STEP}"
else
  CKPT_DIR="/data2/dm05-lab/runs/${RUN_ID}/checkpoint-${STEP}"
fi
OPENDM_DIR="/data/dm05/opendm"
IMAGE="dexmal/opendm:latest"
HEALTH_URL="http://127.0.0.1:${PORT}/health"

case "$ACTION" in
  stop)
    if docker container inspect "${CONTAINER_NAME}" >/dev/null 2>&1; then
      echo "正在停止并移除容器 ${CONTAINER_NAME} ..."
      docker rm -f "${CONTAINER_NAME}" >/dev/null
      echo "已停止 ${CONTAINER_NAME}"
    else
      echo "容器 ${CONTAINER_NAME} 未运行"
    fi
    exit 0
    ;;
  status)
    docker ps -a --filter "name=^/${CONTAINER_NAME}$" --format "table {{.Names}}\t{{.Status}}\t{{.Image}}"
    echo "--- Health (${HEALTH_URL}) ---"
    if curl -sf "${HEALTH_URL}"; then
      echo ""
    else
      echo "服务未就绪或未运行"
      exit 1
    fi
    exit 0
    ;;
  logs)
    docker logs -f --tail 100 "${CONTAINER_NAME}"
    exit 0
    ;;
  test)
    echo "正在向 http://127.0.0.1:${PORT}/v1/infer 发送 G1 8维测试请求 ..."
    python3 - "${PORT}" << 'PYEOF'
import base64, io, json, sys, urllib.request
port = sys.argv[1]
# 最小合法 16x16 黑色 PNG
try:
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (32, 32, 32)).save(buf, format="JPEG")
    img_b64 = base64.b64encode(buf.getvalue()).decode()
except Exception:
    # 1x1 PNG fallback
    img_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="

payload = {
    "observation": {
        "prompt": "Pick up the red tiger with left hand",
        "control_mode": "joint",
        "speed": "0.5",
        "state": [1.33, -1.13, -0.24, -1.68, -0.50, -0.18, -0.03, 73.0],
        "images": {"1": img_b64, "2": img_b64, "3": img_b64},
    }
}
req = urllib.request.Request(
    f"http://127.0.0.1:{port}/v1/infer",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req, timeout=60) as resp:
    res = json.loads(resp.read().decode("utf-8"))
actions = res.get("actions", [])
print(f"OK! HTTP {resp.status}, metadata={res.get('metadata')}")
print(f"action chunk shape: ({len(actions)}, {len(actions[0]) if actions else 0})")
if actions:
    print(f"first step action (8-dim): {[round(x, 4) for x in actions[0]]}")
PYEOF
    exit 0
    ;;
esac

IS_LORA=0
if [[ -f "${CKPT_DIR}/adapter_config.json" ]]; then
  IS_LORA=1
elif [[ ! -f "${CKPT_DIR}/model.safetensors" ]]; then
  echo "错误: 找不到权重文件: ${CKPT_DIR}/(model.safetensors | adapter_config.json)" >&2
  echo "可用快照:" >&2
  ls -d "/data2/dm05-lab/runs/${RUN_ID}"/checkpoint-* "/data2/dm05-lab/runs/${RUN_ID}"/step-* 2>/dev/null >&2 || true
  exit 1
fi
EXTRA_DOCKER_MOUNTS=()
EXTRA_DM05_ARGS=()
if [[ "${IS_LORA}" -eq 1 ]]; then
  EXTRA_DOCKER_MOUNTS+=(-v "/data/dm05/checkpoints:/weights:ro")
  EXTRA_DM05_ARGS+=(--use-lora True --data-config.add-state)
else
  EXTRA_DM05_ARGS+=(--data-config.no-add-state)
fi

# 检查是否已有同端口服务运行
if [[ "${RESTART}" -eq 0 ]] && docker container inspect "${CONTAINER_NAME}" >/dev/null 2>&1; then
  RUNNING="$(docker inspect -f '{{.State.Running}}' "${CONTAINER_NAME}")"
  CUR_CKPT="$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/ckpt"}}{{.Source}}{{end}}{{end}}' "${CONTAINER_NAME}")"
  if [[ "${RUNNING}" == "true" && "${CUR_CKPT}" == "${CKPT_DIR}" ]]; then
    if curl -sf "${HEALTH_URL}" >/dev/null 2>&1; then
      echo "DM0.5 策略服务已在运行 (${CONTAINER_NAME}, step=${STEP}, port=${PORT})"
      curl -sf "${HEALTH_URL}"; echo ""
      exit 0
    fi
  fi
  echo "检测到配置变化或容器异常，正在重建容器 ${CONTAINER_NAME} ..."
  docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
elif [[ "${RESTART}" -eq 1 ]]; then
  docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
fi

DRV="/usr/lib/x86_64-linux-gnu"
VER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | tr -d '[:space:]')"
if [[ ! -f "${DRV}/libcuda.so.${VER}" ]]; then
  echo "错误: 未找到宿主机 CUDA 驱动库 ${DRV}/libcuda.so.${VER}" >&2
  exit 1
fi

echo "正在启动 DM0.5 策略推理服务..."
echo "  容器名称 : ${CONTAINER_NAME}"
echo "  Checkpoint: ${CKPT_DIR}"
echo "  GPU      : ${GPU}"
echo "  端口     : ${PORT}"
echo "  扩散步数 : ${DIFFUSION_STEPS} (backend=${BACKEND})"

docker run -d --name "${CONTAINER_NAME}" \
  --restart unless-stopped \
  --network host \
  --init \
  --shm-size=8g \
  --device=/dev/nvidiactl \
  --device=/dev/nvidia-uvm \
  --device=/dev/nvidia-uvm-tools \
  --device=/dev/nvidia0 \
  --device=/dev/nvidia1 \
  -v /usr/bin/nvidia-smi:/usr/bin/nvidia-smi:ro \
  -v "${DRV}/libnvidia-ml.so.${VER}:${DRV}/libnvidia-ml.so.1:ro" \
  -v "${DRV}/libcuda.so.${VER}:${DRV}/libcuda.so.1:ro" \
  -v "${DRV}/libcuda.so.${VER}:${DRV}/libcuda.so:ro" \
  -v "${DRV}/libnvidia-ptxjitcompiler.so.${VER}:${DRV}/libnvidia-ptxjitcompiler.so.1:ro" \
  -v "${DRV}/libnvidia-nvvm.so.${VER}:${DRV}/libnvidia-nvvm.so.4:ro" \
  -v "${OPENDM_DIR}:/app/opendm:ro" \
  -v "${CKPT_DIR}:/ckpt:ro" \
  "${EXTRA_DOCKER_MOUNTS[@]}" \
  -e CUDA_VISIBLE_DEVICES="${GPU}" \
  -e TRITON_LIBCUDA_PATH="${DRV}" \
  -e HF_HUB_OFFLINE=1 \
  -e WANDB_MODE=disabled \
  -e NO_ALBUMENTATIONS_UPDATE=1 \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -e PYTHONPATH=/app/opendm \
  -e OMP_NUM_THREADS=4 \
  -w /app/opendm \
  --entrypoint /bin/bash \
  "${IMAGE}" \
  -lc "ldconfig 2>/dev/null || true; exec /opt/conda/envs/opendm/bin/python -u /app/opendm/opendm/exp/dm05_exp.py \"\$@\"" -- \
  --task inference \
  --model-config.model-name-or-path /ckpt \
  --model-config.llm-attn-implementation sdpa \
  --model-config.vision-attn-implementation flash_attention_2 \
  --model-config.action-attn-implementation sdpa \
  --trainer-config.model-max-length 1400 \
  --data-config.action-mode ABSOLUTE \
  "${EXTRA_DM05_ARGS[@]}" \
  --inference-config.port "${PORT}" \
  --inference-config.output-action-dim 8 \
  --inference-config.diffusion-steps "${DIFFUSION_STEPS}" \
  --inference-config.backend "${BACKEND}" >/dev/null

echo "等待模型加载（通常需要 20~60 秒）..."
for i in $(seq 1 180); do
  if curl -sf "${HEALTH_URL}" >/tmp/dm05_policy_health_${PORT}.json 2>/dev/null; then
    echo "DM0.5 策略服务启动成功! (${i}s)"
    cat "/tmp/dm05_policy_health_${PORT}.json"
    echo ""
    echo "推理接口: http://192.168.31.37:${PORT}/v1/infer"
    echo "健康检查: http://192.168.31.37:${PORT}/health"
    exit 0
  fi
  if [[ "$(docker inspect -f '{{.State.Running}}' "${CONTAINER_NAME}" 2>/dev/null || echo false)" != "true" ]]; then
    echo "错误: 容器 ${CONTAINER_NAME} 已提前退出，最近日志如下:" >&2
    docker logs --tail 40 "${CONTAINER_NAME}" >&2 || true
    exit 1
  fi
  if (( i % 10 == 0 )); then
    echo "  仍在加载模型... (${i}s)"
  fi
  sleep 1
done

echo "错误: 等待 180s 后服务仍未就绪，最近日志如下:" >&2
docker logs --tail 40 "${CONTAINER_NAME}" >&2 || true
exit 1
