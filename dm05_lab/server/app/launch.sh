#!/usr/bin/env bash
set -euo pipefail
base=/data2/dm05-lab
cd "$base"
install -d -m 700 -o pi05 -g pi05 catalog runs
if ! systemctl is-active --quiet dm05-catalog; then
  systemd-run --unit=dm05-catalog --collect --uid=pi05 --property=Restart=on-failure --property=ProtectSystem=strict --property=ReadWritePaths=/data/pi05-g1/database --property=ReadOnlyPaths=/data/pi05-g1/database/lab.sqlite --property=ReadWritePaths="$base/catalog" /usr/bin/python3 "$base/app/catalog.py"
fi
drv=/usr/lib/x86_64-linux-gnu
ver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
test -f "$drv/libcuda.so.$ver"
test -f "$base/app/api.py"
test -f /data/dm05/checkpoints/DM05/model.safetensors
if docker container inspect dm05-lab >/dev/null 2>&1; then
  if [[ "$(docker inspect -f '{{.State.Running}}' dm05-lab)" != true ]]; then
    docker start dm05-lab
  fi
  exit 0
fi
docker run -d --name dm05-lab --network none --cap-drop ALL --security-opt no-new-privileges --user "$(id -u pi05):$(id -g pi05)" --init --shm-size=4g \
  --device=/dev/nvidiactl --device=/dev/nvidia-uvm --device=/dev/nvidia-uvm-tools --device=/dev/nvidia0 --device=/dev/nvidia1 \
  -v "$drv/libnvidia-ml.so.$ver:$drv/libnvidia-ml.so.1:ro" -v "$drv/libcuda.so.$ver:$drv/libcuda.so.1:ro" \
  -v "$drv/libnvidia-ptxjitcompiler.so.$ver:$drv/libnvidia-ptxjitcompiler.so.1:ro" -v "$drv/libnvidia-nvvm.so.$ver:$drv/libnvidia-nvvm.so.4:ro" \
  -v /data/dm05/opendm:/app/opendm:ro -v /data/dm05/checkpoints:/weights:ro -v /data/pi05-g1/datasets/processed:/datasets:ro \
  -v "$base/catalog:/catalog:ro" -v "$base/runs:/runs" -v "$base/app:/lab:ro" \
  -e HOME=/tmp -e USER=dm05 -e HF_HUB_OFFLINE=1 -e WANDB_MODE=disabled -e NO_ALBUMENTATIONS_UPDATE=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/lab:/app/opendm -e OMP_NUM_THREADS=4 \
  -w /lab --entrypoint /opt/conda/envs/opendm/bin/python dexmal/opendm:latest -u -m uvicorn api:app --uds /runs/lab.sock --no-access-log
