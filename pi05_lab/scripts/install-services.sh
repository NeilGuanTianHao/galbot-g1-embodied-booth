#!/bin/bash
set -euo pipefail
cd /opt/pi05-g1
for role in worker web; do
  unit="/etc/systemd/system/pi05-lab-$role.service"
  if [ -e "$unit" ] && ! grep -q '/opt/pi05-g1/scripts/service.sh' "$unit"; then echo "Name already in use"; exit 1; fi
  cat > "$unit" <<UNIT
[Unit]
Description=PI0.5 LAB $role
After=network.target local-fs.target
RequiresMountsFor=/data/pi05-g1
[Service]
Type=simple
User=pi05
Group=pi05
WorkingDirectory=/opt/pi05-g1
ExecStart=/bin/bash /opt/pi05-g1/scripts/service.sh $role
Restart=on-failure
RestartSec=5
TimeoutStopSec=300
UMask=0027
NoNewPrivileges=yes
PrivateTmp=yes
ProtectHome=yes
ProtectSystem=strict
ReadWritePaths=/data/pi05-g1
ReadOnlyPaths=/data/pi05-g1/models /data/pi05-g1/environments /data/pi05-g1/src
InaccessiblePaths=-/data/ebp -/data/an -/data/ai-data
RestrictAddressFamilies=AF_UNIX AF_INET AF_INET6 AF_NETLINK
IPAddressDeny=any
IPAddressAllow=localhost
[Install]
WantedBy=multi-user.target
UNIT
  chmod 644 "$unit"
done
systemctl daemon-reload
systemctl enable --now pi05-lab-worker pi05-lab-web
