#!/bin/bash
# Reproduce the deployment in an empty pi05 tree. Existing installations are never replaced.
set -euo pipefail
umask 027
P=/opt/pi05-g1
D=/data/pi05-g1
[[ $(id -un) == pi05 ]] || { echo 'Run as pi05'; exit 1; }
cd "$P"
export HOME="$D" UV_CACHE_DIR=$D/cache/uv GIT_LFS_SKIP_SMUDGE=1 GIT_TERMINAL_PROMPT=0 TMPDIR=$D/tmp
for path in openpi "$D/datasets/fixtures/synthetic-v1" "$D/datasets/processed/fixture1" "$D/src/lerobot" "$D/environments/train" "$D/environments/web" "$D/environments/nccl28"; do
  if [[ -e "$path" ]]; then echo "Already exists $path"; exit 1; fi
done
# A clean installation must not inherit this host's workload exceptions or evidence.
for record in reports/capabilities.json configs/shared-gpu.json; do
  if [[ -f "$record" ]]; then
    cp --no-clobber "$record" "$record.source"
    cmp "$record" "$record.source"
    printf '{}\n' > "$record"
  fi
done
if [[ ! -f "$D/models/base-manifest.json" ]]; then
  cp configs/base-manifest.json "$D/models/base-manifest.json"
fi
git_fetch(){
  git init "$2"
  git -C "$2" remote add origin "$1"
  git -C "$2" fetch --depth 1 origin "$3"
  git -C "$2" checkout --detach FETCH_HEAD
  test "$(git -C "$2" rev-parse HEAD)" = "$3"
}
git_fetch https://github.com/Physical-Intelligence/openpi.git openpi 215abfb217dbac7d5f1273282331b9b1866c0479
git -C openpi submodule update --init --recursive --depth 1
echo '793488b5a55bb87200db90a61fd0af51922b686d94e1da4f4c587ab119b37d74  openpi/uv.lock' | sha256sum --check
git_fetch https://github.com/huggingface/lerobot.git "$D/src/lerobot" 0cf864870cf29f4738d3ade893e6fd13fbd7cdb5
uv python install 3.11.18
uv venv --python 3.11.18 "$D/environments/web"
uv venv --python 3.11.18 "$D/environments/train"
T=$D/environments/train/bin/python
W=$D/environments/web/bin/python
uv pip install --python "$W" -r configs/web.txt
uv pip install --python "$T" --require-hashes --no-deps -r configs/official.txt
uv pip install --python "$T" --no-deps -e openpi -e openpi/packages/openpi-client -e "$D/src/lerobot"
uv pip check --python "$T"
uv pip install --target "$D/environments/nccl28" --python "$T" nvidia-nccl-cu12==2.28.9
sha256sum -c reports/nccl28.sha256
"$W" scripts/base.py
source scripts/env.sh
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
"$T" tests/fixture.py "$D/datasets/fixtures/synthetic-v1"
"$T" -m adapters.convert "$D/datasets/fixtures/synthetic-v1" "$D/datasets/processed/fixture1"
(cd frontend && npm ci --no-audit --no-fund && npm run build)
