#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Galbot G1 腕部力矩/力感应自动松爪交付脚本（支持左臂 / 右臂）

基于 3 组实机人手抓握玩偶数据（175243 / 175528 / 175838）提炼的物理规律：
1. 腕部六维传感器原始值包含固定零偏与玩偶重力，不能直接对原始三轴求和；
   必须先做自动去皮：Δτ = τ - τ0, ΔF = F - F0。
2. 不同方向拉扯会导致 ΔTx / ΔTy 正负抵消（带符号代数和可能接近 0），
   而去皮后的三维矢量模长 ||Δτ|| 与 ||ΔF|| 是方向无关的不变量：
   - 静止噪声：||Δτ|| <= 0.015 Nm, ||ΔF|| <= 0.40 N
   - 短暂误碰（0.1~0.2s）：||Δτ|| <= 0.19 Nm, ||ΔF|| <= 1.0 N
   - 人手抓紧玩偶（3人×4方向全部实测）：||Δτ|| = 0.82~3.26 Nm, ||ΔF|| = 8.9~18.4 N
3. 判定条件（兼顾侧向拉扯与正前方轴向直拉）：
   (||Δτ|| >= 0.35 Nm 或 ||ΔF|| >= 3.0 N) 且连续持续 >= 0.25 s
   -> 判定人手已握紧玩偶，立即平滑打开夹爪交付。

运行方式：
  # 只读测试（检测并打印触发，不实际松爪）
  python3 /home/galbot/g1_tools/torque_release_gripper.py --arm left --dry-run

  # 实机感应松爪（识别到握紧后自动松爪并退出；加 --loop 可连续等待）
  python3 /home/galbot/g1_tools/torque_release_gripper.py --arm left --live
"""

import argparse
import math
import os
import signal
import sys
import time

# 自动补齐机器人端 SDK 环境（终端未加载 bashrc 也可直接运行）
os.environ.setdefault("GALBOT_CONFIG_DIR", "/userdata/config/pw1")
_ld = os.environ.get("LD_LIBRARY_PATH", "")
if "/data/galbot/lib" not in _ld:
    os.environ["LD_LIBRARY_PATH"] = "/usr/lib/aarch64-linux-gnu:/data/galbot/lib" + (":" + _ld if _ld else "")
    os.environ["PYTHONPATH"] = "/data/galbot/lib" + (":" + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")
    os.execv(sys.executable, [sys.executable] + sys.argv)
if "/data/galbot/lib" not in sys.path:
    sys.path.insert(0, "/data/galbot/lib")

from galbot_sdk.g1 import ControlStatus, GalbotOneFoxtrotSensor, GalbotRobot


ARM_SENSOR_MAP = {
    "left": {
        "sensor": GalbotOneFoxtrotSensor.LEFT_WRIST_FORCE,
        "gripper": "left_gripper",
    },
    "right": {
        "sensor": GalbotOneFoxtrotSensor.RIGHT_WRIST_FORCE,
        "gripper": "right_gripper",
    },
}


def _median(vals):
    s = sorted(vals)
    return s[len(s) // 2]


class WristGraspReleaseDetector:
    """可独立复用的腕部力矩/力人手握紧检测器（后续可直接导入 hand_track_delivery.py 组合）"""

    def __init__(self, torque_th_nm=0.35, force_th_n=3.0, hold_s=0.25):
        self.torque_th_nm = float(torque_th_nm)
        self.force_th_n = float(force_th_n)
        self.hold_s = float(hold_s)
        self.base_t = (0.0, 0.0, 0.0)
        self.base_f = (0.0, 0.0, 0.0)
        self.above_since = None

    def tare(self, robot: GalbotRobot, sensor, samples=16, interval_s=0.05):
        """在夹着玩偶静止状态下自动去皮，采集基准 (τ0, F0)"""
        txs, tys, tzs = [], [], []
        fxs, fys, fzs = [], [], []
        for _ in range(samples * 2):
            d = robot.get_force_sensor_data(sensor, calibrated=False)
            if d and d.get("torque") and d.get("force"):
                t, f = d["torque"], d["force"]
                txs.append(float(t["x"]))
                tys.append(float(t["y"]))
                tzs.append(float(t["z"]))
                fxs.append(float(f["x"]))
                fys.append(float(f["y"]))
                fzs.append(float(f["z"]))
                if len(txs) >= samples:
                    break
            time.sleep(interval_s)
        if len(txs) < 5:
            raise RuntimeError("去皮失败：未能读取足够的腕部六维传感器数据")
        self.base_t = (_median(txs), _median(tys), _median(tzs))
        self.base_f = (_median(fxs), _median(fys), _median(fzs))
        self.above_since = None
        return self.base_t, self.base_f

    def update(self, data, now=None):
        """
        输入单帧 get_force_sensor_data 返回字典，返回:
          (triggered: bool, dt_norm: float, df_norm: float, hold_elapsed: float)
        """
        if now is None:
            now = time.monotonic()
        if not data or not data.get("torque") or not data.get("force"):
            self.above_since = None
            return False, 0.0, 0.0, 0.0
        t, f = data["torque"], data["force"]
        dtx = float(t["x"]) - self.base_t[0]
        dty = float(t["y"]) - self.base_t[1]
        dtz = float(t["z"]) - self.base_t[2]
        dfx = float(f["x"]) - self.base_f[0]
        dfy = float(f["y"]) - self.base_f[1]
        dfz = float(f["z"]) - self.base_f[2]

        dt_norm = math.sqrt(dtx * dtx + dty * dty + dtz * dtz)
        df_norm = math.sqrt(dfx * dfx + dfy * dfy + dfz * dfz)

        if dt_norm >= self.torque_th_nm or df_norm >= self.force_th_n:
            if self.above_since is None:
                self.above_since = now
            held = now - self.above_since
            return (held >= self.hold_s), dt_norm, df_norm, held
        else:
            self.above_since = None
            return False, dt_norm, df_norm, 0.0


def main():
    parser = argparse.ArgumentParser(description="Galbot G1 腕部力矩/力感应自动松爪")
    parser.add_argument("--arm", choices=["left", "right"], default="left", help="选择手臂 (left / right)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="实机模式：识别到握紧后自动松开夹爪（默认）")
    mode.add_argument("--dry-run", action="store_true", help="只读模式：仅打印触发日志，不实际松爪")
    parser.add_argument("--torque-th", type=float, default=0.35, help="去皮力矩模长阈值 Nm（默认 0.35）")
    parser.add_argument("--force-th", type=float, default=3.0, help="去皮力模长阈值 N（默认 3.0）")
    parser.add_argument("--hold-s", type=float, default=0.25, help="持续触发防抖时间 s（默认 0.25）")
    parser.add_argument("--open-width", type=float, default=0.10, help="松爪目标宽度 m（默认 0.10）")
    parser.add_argument("--open-speed", type=float, default=0.08, help="松爪速度 m/s（默认 0.08）")
    parser.add_argument("--loop", action="store_true", help="松爪后不退出，3 秒后重新去皮继续监测")
    args = parser.parse_args()

    is_live = not bool(args.dry_run)
    cfg = ARM_SENSOR_MAP[args.arm]
    sensor = cfg["sensor"]
    gripper = cfg["gripper"]

    stop_flag = False

    def _on_sig(signum, frame):
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    r = GalbotRobot()
    if not r.init(set()):
        print("ERROR: GalbotRobot 初始化失败", flush=True)
        sys.exit(1)

    try:
        time.sleep(1.2)
        det = WristGraspReleaseDetector(
            torque_th_nm=args.torque_th,
            force_th_n=args.force_th,
            hold_s=args.hold_s,
        )
        print(f"正在自动去皮（请保持玩偶静止约 0.8 秒，arm={args.arm}）...", flush=True)
        bt, bf = det.tare(r, sensor)
        print(
            f"去皮完成: Base_T=({bt[0]:+.3f}, {bt[1]:+.3f}, {bt[2]:+.3f}) Nm | "
            f"Base_F=({bf[0]:+.1f}, {bf[1]:+.1f}, {bf[2]:+.1f}) N",
            flush=True,
        )
        print(
            f"开始监测（MODE={'LIVE' if is_live else 'DRY_RUN'}，阈值 ||dT||>={args.torque_th}Nm 或 "
            f"||dF||>={args.force_th}N 持续 {args.hold_s}s，按 Ctrl+C 退出）...",
            flush=True,
        )

        last_log = 0.0
        while not stop_flag:
            now = time.monotonic()
            data = r.get_force_sensor_data(sensor, calibrated=False)
            triggered, dt_norm, df_norm, held = det.update(data, now=now)

            if (now - last_log) >= 0.4 or held > 0:
                print(
                    f"  ||dT||={dt_norm:5.3f} Nm | ||dF||={df_norm:5.2f} N | hold={held:.2f}s",
                    flush=True,
                )
                last_log = now

            if triggered:
                print(
                    f"\n>>> 检测到人手握紧玩偶！( ||dT||={dt_norm:.3f} Nm, ||dF||={df_norm:.2f} N, 持续 {held:.2f}s )",
                    flush=True,
                )
                if is_live:
                    st = r.set_gripper_command(gripper, args.open_width, args.open_speed, 10.0, True)
                    print(f">>> 已执行松开 {gripper}: status={st}, target={args.open_width * 1000:.0f} mm", flush=True)
                    if st != ControlStatus.SUCCESS:
                        print(f"WARNING: 松爪返回非 SUCCESS 状态: {st}", flush=True)
                else:
                    print(">>> [DRY_RUN] 模拟松爪触发成功（未实际移动夹爪）", flush=True)

                if not args.loop:
                    break
                print("3 秒后重新去皮进入下一轮监测...", flush=True)
                time.sleep(3.0)
                if not stop_flag:
                    det.tare(r, sensor)
                    print("重新去皮完成，继续监测...", flush=True)

            time.sleep(0.05)  # 20 Hz 采样
    finally:
        r.request_shutdown()
        r.wait_for_shutdown()
        r.destroy()


if __name__ == "__main__":
    main()
