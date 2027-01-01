#!/bin/bash
export P=/opt/pi05-g1 D=/data/pi05-g1
export HOME="$D" TMPDIR="$D/tmp" UV_CACHE_DIR="$D/cache/uv"
export T="$D/environments/train/bin/python" W="$D/environments/web/bin/python"
export PYTHONPATH="$P:$P/openpi:$P/openpi/src:$P/openpi/packages/openpi-client/src"
export OPENPI_DATA_HOME="$D/cache/openpi" HF_HOME="$D/cache/huggingface"
export WANDB_MODE=disabled HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export JAX_COMPILATION_CACHE_DIR="$D/cache/jax" XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1
export JAX_PLATFORMS=cuda
unset LD_LIBRARY_PATH
cd "$P" || exit 1

export CUDA_CACHE_MAXSIZE=4294967296 NCCL_SOCKET_IFNAME=lo
export LD_PRELOAD="$D/environments/nccl28/nvidia/nccl/lib/libnccl.so.2"
