#!/bin/bash
set -euo pipefail
cd /opt/pi05-g1
S=/data2/pi05-g1/data-studio
[[ $(findmnt -rn -M /data2 -o UUID) == 7add86af-a949-4111-b3de-9d3033efe7a2 ]]
[[ $(findmnt -rn -M /data -o UUID) == 015bb65b-9ff9-4748-a437-ed502a5e0a88 ]]
test -d "$S/inbox"
if [[ ! -e "$S/imports" ]]; then install -d -o root -g pi05 -m 2750 "$S/imports"; fi
cat >/etc/systemd/system/pi05-browser.service <<'UNIT'
[Unit]
Description=PI0.5 LAB local dataset browser
RequiresMountsFor=/data/ebp/datasets /data2/pi05-g1/data-studio
ConditionPathIsMountPoint=/data2
ConditionPathIsMountPoint=/data
[Service]
User=ebp
Group=pi05
SupplementaryGroups=ebp
ExecStart=/usr/bin/python3 -I -B /opt/pi05-g1/scripts/studio_browser.py
WorkingDirectory=/opt/pi05-g1
RuntimeDirectory=pi05-browser
RuntimeDirectoryMode=0750
ProtectSystem=strict
ProtectHome=yes
NoNewPrivileges=yes
PrivateTmp=yes
PrivateDevices=yes
PrivateNetwork=yes
RestrictAddressFamilies=AF_UNIX
InaccessiblePaths=/data/pi05-g1 -/data2/pi05-g1/full-tests
ReadOnlyPaths=/data/ebp /var/lib/ebp /data2/pi05-g1/data-studio/imports
ReadWritePaths=/data2/pi05-g1/data-studio/inbox
UMask=0027
MemoryMax=512M
CPUQuota=50%
Nice=15
IOSchedulingClass=idle
Restart=on-failure
RestartSec=5
[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl enable --now pi05-browser.service
