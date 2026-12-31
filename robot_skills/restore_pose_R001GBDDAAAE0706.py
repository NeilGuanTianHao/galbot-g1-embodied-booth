#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Galbot G1 一键恢复指定姿态脚本（设备 SN: R001GBDDAAAE0706 / IP: 192.168.31.167）

记录时间：2026-12-18 22:37:17
固件版本：GBS_1.18.2.0.rc68（Hardware v2.2）

安全恢复顺序（先头部与双臂，最后腿部）：
1. head      (2 关节)
2. left_arm  (7 关节)
3. right_arm (7 关节)
4. leg       (5 关节)

用法（在机器人 Orin 终端运行）：
  # 交互确认后执行恢复（默认速度 0.2 rad/s）
  GALBOT_CONFIG_DIR=/userdata/config/pw1 \\
  LD_LIBRARY_PATH=/data/galbot/lib \\
  PYTHONPATH=/data/galbot/lib \\
  python3 -u /home/galbot/g1_tools/restore_pose_R001GBDDAAAE0706.py

  # 免交互一键恢复（适合脚本/快捷方式调用）
  python3 -u /home/galbot/g1_tools/restore_pose_R001GBDDAAAE0706.py --yes

  # 只读对比当前姿态与目标姿态的差值（不移动）
  python3 -u /home/galbot/g1_tools/restore_pose_R001GBDDAAAE0706.py --dry-run
"""

import argparse
import math
import threading
import time
from galbot_sdk.g1 import ControlStatus, GalbotRobot


EXPECTED_SN = "R001GBDDAAAE0706"

# ============================================================
# 记录的全身目标姿态（2026-12-18 22:37:17 实测，单位：rad）
# ============================================================

SAVED_POSE = {
    "head": [
        0.008460862562060356,
        0.4935988,
    ],
    "left_arm": [
        2.722504138946533,
        -1.5382457971572876,
        -0.6289555430412292,
        -2.1685452461242676,
        -0.11969815939664841,
        -0.7431908249855042,
        0.022483332082629204,
    ],
    "right_arm": [
        -2.723294734954834,
        1.5226426124572754,
        0.5798437595367432,
        2.0973830223083496,
        0.07257602363824844,
        0.7407927513122559,
        -0.043216098099946976,
    ],
    "leg": [
        0.7434054613113403,
        1.8636548519134521,
        1.121291995048523,
        2.3968450477696024e-05,
        -0.00015579492901451886,
    ],
}

SAFE_ORDER = ("head", "left_arm", "right_arm", "leg")
DEFAULT_SPEED = 0.2
DEFAULT_TIMEOUT = 40.0
SKIP_TOL_RAD = 0.01  # 已在目标角度 0.01 rad 内则无需重复动作


def read_group(robot: GalbotRobot, group: str) -> list:
    return [float(v) for v in robot.get_joint_positions(joint_groups=[group])]


def move_group(robot: GalbotRobot, group: str, target: list, speed: float, timeout: float, retry: int = 2) -> bool:
    cur = read_group(robot, group)
    max_diff = max(abs(a - b) for a, b in zip(cur, target))
    print(f"\n>>> 恢复 [{group}]  当前最大偏差: {max_diff:.4f} rad ({math.degrees(max_diff):.2f}°)")
    print(f"    当前: {[round(x, 4) for x in cur]}")
    print(f"    目标: {[round(x, 4) for x in target]}")

    if max_diff <= SKIP_TOL_RAD:
        print("    ✅ 已处于目标位姿，跳过移动")
        return True

    for attempt in range(retry + 1):
        t0 = time.monotonic()
        st = robot.set_joint_positions(target, [group], [], True, speed, timeout)
        dt = time.monotonic() - t0
        if st == ControlStatus.SUCCESS:
            time.sleep(0.3)
            after = read_group(robot, group)
            err = max(abs(a - b) for a, b in zip(after, target))
            print(f"    ✅ 恢复成功 (耗时 {dt:.2f}s, 到位最大误差 {err:.4f} rad)")
            return True
        if attempt < retry:
            print(f"    ⚠️  执行返回 {st}，1 秒后第 {attempt + 1} 次重试...")
            time.sleep(1.0)
        else:
            print(f"    ❌ 恢复失败，最终状态: {st}")
    return False


def main():
    parser = argparse.ArgumentParser(description=f"一键恢复 Galbot G1 ({EXPECTED_SN}) 记录姿态")
    parser.add_argument("--yes", "-y", action="store_true", help="跳过交互确认，直接一键执行")
    parser.add_argument("--dry-run", action="store_true", help="仅只读对比当前姿态与目标姿态，不执行运动")
    parser.add_argument("--speed", type=float, default=DEFAULT_SPEED, help="最大关节速度 rad/s（默认 0.2）")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help="单组超时秒数（默认 40.0）")
    parser.add_argument(
        "--groups",
        default="head,left_arm,right_arm,leg",
        help="需要恢复的关节组（逗号分隔，默认全部按安全顺序 head,left_arm,right_arm,leg）",
    )
    args = parser.parse_args()

    req_groups = [g.strip() for g in args.groups.split(",") if g.strip() in SAVED_POSE]
    # 始终强制按安全顺序排列（先头臂、后腿部）
    groups = [g for g in SAFE_ORDER if g in req_groups]
    if not groups:
        raise SystemExit("未指定有效的关节组（可选: head, left_arm, right_arm, leg）")

    speed = max(0.05, min(float(args.speed), 0.9))

    robot = GalbotRobot()
    if not robot.init(set()):
        raise SystemExit("❌ GalbotRobot 初始化失败")

    try:
        time.sleep(0.5)
        try:
            dev = robot.get_device_information()
            sn = dev.get("serial_number", "UNKNOWN") if isinstance(dev, dict) else str(dev)
            print(f"🤖 当前连接设备 SN: {sn}")
            if sn != EXPECTED_SN:
                print(f"⚠️  警告：当前设备 SN ({sn}) 与记录姿态的设备 ({EXPECTED_SN}) 不一致！")
        except Exception:
            pass

        bms = robot.get_bms_information()
        charging = bms.get("charging_status")
        soc = bms.get("battery_level", -1)
        print(f"🔋 电量: {soc:.1f}% | 充电状态: {charging}")

        print("\n=== 当前姿态 vs 目标姿态偏差 ===")
        for g in groups:
            cur = read_group(robot, g)
            tgt = SAVED_POSE[g]
            diff = max(abs(a - b) for a, b in zip(cur, tgt))
            print(f"  {g:10s}: max_diff = {diff:.4f} rad ({math.degrees(diff):5.2f}°)")

        if args.dry_run:
            print("\n[DRY-RUN] 只读检查完成，未下发任何运动指令。")
            return

        if charging is not False:
            raise RuntimeError("检测到机器人处于充电状态（charging_status != False），已拒绝运动，请先拔掉充电线。")

        print("\n✅ 直接执行模式：跳过按键确认，开始恢复姿态...")

        # 确保控制器已启动
        for g in groups:
            st_c = robot.start_controller(g)
            print(f"start_controller({g}) -> {st_c}")
        time.sleep(0.1)

        # 上半身 (head / left_arm / right_arm) 并发恢复以大幅缩短耗时，腿部最后单独校验
        upper = [g for g in groups if g != "leg"]
        results = {}

        def _worker(grp):
            results[grp] = move_group(robot, grp, SAVED_POSE[grp], speed=speed, timeout=args.timeout)

        threads = [threading.Thread(target=_worker, args=(g,)) for g in upper]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        all_ok = all(results.get(g, False) for g in upper)
        if "leg" in groups:
            ok_leg = move_group(robot, "leg", SAVED_POSE["leg"], speed=min(speed, 0.35), timeout=args.timeout)
            all_ok = all_ok and ok_leg

        print("\n" + "=" * 52)
        if all_ok:
            print("🎉 全身目标姿态恢复完成！")
        else:
            print("⚠️  部分关节组恢复未成功，请检查上述日志。")
        print("=" * 52)

    finally:
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()


if __name__ == "__main__":
    main()
