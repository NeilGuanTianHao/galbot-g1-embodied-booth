#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Galbot G1 一键关闭左臂夹爪（left_gripper）

默认参数：
- 目标闭合宽度: 0.00 m（夹持物体时遇到设定力度会自动停住）
- 速度: 0.05 m/s
- 力度: 10.0（轻柔夹取娃娃，可按需通过 --effort 调整）

运行方式（在机器人 Orin 上）：
  GALBOT_CONFIG_DIR=/userdata/config/pw1 \\
  LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu:/data/galbot/lib \\
  PYTHONPATH=/data/galbot/lib \\
  python3 /home/galbot/g1_tools/left_gripper_close.py
"""

import argparse
import os
import sys
import time

# 自动补齐机器人端 SDK 环境（即使终端未加载 bashrc 也可直接运行）
os.environ.setdefault("GALBOT_CONFIG_DIR", "/userdata/config/pw1")
_ld = os.environ.get("LD_LIBRARY_PATH", "")
if "/data/galbot/lib" not in _ld:
    os.environ["LD_LIBRARY_PATH"] = "/usr/lib/aarch64-linux-gnu:/data/galbot/lib" + (":" + _ld if _ld else "")
    os.environ["PYTHONPATH"] = "/data/galbot/lib" + (":" + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")
    os.execv(sys.executable, [sys.executable] + sys.argv)
if "/data/galbot/lib" not in sys.path:
    sys.path.insert(0, "/data/galbot/lib")

from galbot_sdk.g1 import ControlStatus, GalbotRobot


def main():
    parser = argparse.ArgumentParser(description="一键关闭 Galbot G1 左臂夹爪")
    parser.add_argument("--width", type=float, default=0.0, help="目标闭合宽度 m（范围 0.0~0.12，默认 0.0）")
    parser.add_argument("--speed", type=float, default=0.05, help="运动速度 m/s（范围 0~0.2，默认 0.05）")
    parser.add_argument("--effort", type=float, default=10.0, help="夹持力度（范围 0~100，默认 10.0）")
    args = parser.parse_args()

    width_m = max(0.0, min(float(args.width), 0.12))
    speed = max(0.005, min(float(args.speed), 0.2))
    effort = max(1.0, min(float(args.effort), 100.0))

    r = GalbotRobot()
    if not r.init(set()):
        print("ERROR: GalbotRobot 初始化失败", flush=True)
        sys.exit(1)

    try:
        time.sleep(1.2)
        st_before = r.get_gripper_state("left_gripper")
        if st_before is not None:
            print(f"关闭前 left_gripper 宽度: {st_before.width * 1000:.1f} mm", flush=True)

        status = r.set_gripper_command("left_gripper", width_m, speed, effort, True)
        time.sleep(0.2)
        st_after = r.get_gripper_state("left_gripper")
        after_str = f"{st_after.width * 1000:.1f} mm" if st_after is not None else "N/A"
        print(f"关闭左臂夹爪完成: status={status}, 目标={width_m * 1000:.1f} mm, 当前={after_str}", flush=True)
        if status != ControlStatus.SUCCESS:
            sys.exit(2)
    finally:
        r.request_shutdown()
        r.wait_for_shutdown()
        r.destroy()


if __name__ == "__main__":
    main()
