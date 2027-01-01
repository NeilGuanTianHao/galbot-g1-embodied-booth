#!/bin/bash
set -euo pipefail
cat >/etc/systemd/system/pi05-inspect.service <<'UNIT'
[Unit]
Description=PI0.5 LAB verify closed snapshots
After=pi05-intake.service
RequiresMountsFor=/data/pi05-g1 /data2/pi05-g1/data-studio
ConditionPathIsMountPoint=/data2
[Service]
Type=oneshot
User=pi05
Group=pi05
WorkingDirectory=/opt/pi05-g1
ExecStart=/bin/bash -c 'source scripts/env.sh; export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1; exec "$T" -m backend.intake'
ProtectSystem=strict
ProtectHome=yes
NoNewPrivileges=yes
PrivateTmp=yes
PrivateDevices=yes
PrivateNetwork=yes
InaccessiblePaths=-/data/ebp -/var/lib/ebp
ReadWritePaths=/data/pi05-g1/database
UMask=0027
CPUQuota=250%
MemoryMax=6G
Nice=15
IOSchedulingClass=idle
UNIT
cat >/etc/systemd/system/pi05-inspect.timer <<'UNIT'
[Unit]
Description=Check closed EBP datasets
[Timer]
OnBootSec=50
OnUnitInactiveSec=60
AccuracySec=5s
[Install]
WantedBy=timers.target
UNIT
systemctl daemon-reload
systemctl enable --now pi05-inspect.timer
systemctl start --no-block pi05-inspect
