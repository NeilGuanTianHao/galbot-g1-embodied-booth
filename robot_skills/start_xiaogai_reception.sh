#!/usr/bin/env bash
set -e
pkill -f '[g]1_upper_body_reception' 2>/dev/null || true
pkill -f '[g]albot_reception' 2>/dev/null || true
sleep 0.8
pkill -9 -f '[g]1_upper_body_reception' 2>/dev/null || true
sleep 0.3
exec python3 -u /home/galbot/g1_tools/g1_upper_body_reception.py
