#!/bin/bash
set -euo pipefail
[[ $(findmnt -rn -M /data2 -o UUID) == 7add86af-a949-4111-b3de-9d3033efe7a2 ]]
install -d -m 750 -o pi05 -g pi05 /data2/pi05-g1/studio-checkpoints
install -d /etc/systemd/system/pi05-lab-worker.service.d
cat >/etc/systemd/system/pi05-lab-worker.service.d/studio.conf <<'UNIT'
[Unit]
RequiresMountsFor=/data2/pi05-g1/studio-checkpoints
[Service]
ReadWritePaths=/data2/pi05-g1/studio-checkpoints
ReadOnlyPaths=/data2/pi05-g1/data-studio/inbox
UNIT
systemctl daemon-reload
