#!/bin/bash
set -euo pipefail
cd /opt/pi05-g1
S=/data2/pi05-g1/data-studio
[[ $(findmnt -rn -M /data2 -o UUID) == 7add86af-a949-4111-b3de-9d3033efe7a2 ]]
[[ $(findmnt -rn -M /data -o UUID) == 015bb65b-9ff9-4748-a437-ed502a5e0a88 ]]
install -d -m 0750 -o root -g pi05 "$S"
install -d -m 2750 -o ebp -g pi05 "$S/inbox"
cat >/etc/systemd/system/pi05-intake.service <<'UNIT'
[Unit]
Description=PI0.5 LAB read-only closed EBP intake
RequiresMountsFor=/data/ebp/datasets /data2/pi05-g1/data-studio
ConditionPathIsMountPoint=/data2
[Service]
Type=oneshot
User=ebp
Group=pi05
SupplementaryGroups=ebp
ExecStart=/usr/bin/python3 -I -B /opt/pi05-g1/scripts/ebp_snapshot.py
WorkingDirectory=/opt/pi05-g1
ProtectSystem=strict
ProtectHome=yes
NoNewPrivileges=yes
PrivateTmp=yes
PrivateDevices=yes
PrivateNetwork=yes
RestrictAddressFamilies=AF_UNIX
InaccessiblePaths=/data/pi05-g1 -/data2/pi05-g1/full-tests
ReadOnlyPaths=/data/ebp /var/lib/ebp
ReadWritePaths=/data2/pi05-g1/data-studio/inbox
UMask=0027
MemoryMax=512M
CPUQuota=50%
Nice=15
IOSchedulingClass=idle
UNIT
cat >/etc/systemd/system/pi05-intake.timer <<'UNIT'
[Unit]
Description=Poll closed G1 recordings
[Timer]
OnBootSec=30
OnUnitInactiveSec=90
AccuracySec=10s
[Install]
WantedBy=timers.target
UNIT
systemctl daemon-reload
systemctl enable --now pi05-intake.timer
systemctl start --no-block pi05-intake.service
