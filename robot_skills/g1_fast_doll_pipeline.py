#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Galbot G1 板端单进程极速全流程编排器 (/home/galbot/g1_tools/g1_fast_doll_pipeline.py)

核心提速架构（1+2+3+4 全部落地）：
  1. 全程只初始化 1 次 GalbotRobot() SDK（5 相机联合初始化），彻底消除 4 次进程/DDS 冷启动 (~12-15s)
  2. 后台线程在 Step 2-5 期间预加载 YOLOv8n-pose TensorRT FP16 引擎，Step 6 交付 0s 等待
  3. Step 2 并发恢复 head/left_arm/right_arm (@ 0.70 rad/s) + 同步张开左夹爪 100mm，Step 4 跳过重复复位
  4. Step 3 (B->A) 与 Step 5 (A->B) 提速至 0.30/0.35 m/s + 近距平滑减速防超调
  5. Step 4 抓取撤离回 START_Q 提速至 0.55 rad/s，Step 6 摆交付基准位提速至 0.60 rad/s
"""

from __future__ import annotations

import argparse
import math
import os
import signal
import sys
import threading
import time
import types

sys.path.insert(0, "/home/galbot/g1_tools")
sys.path.insert(0, "/data/galbot/lib")

import numpy as np
from galbot_sdk.g1 import ControlStatus, GalbotRobot, SensorType

import restore_pose_R001GBDDAAAE0706 as restore_mod
import move_A_to_B as move_ab_mod
import move_B_to_A as move_ba_mod
import visual_calibrated_grasp as calib_mod
import pose_track_and_release as pose_mod
import visual_basket_place as basket_mod


DOLL_INSTRUCTIONS = {
    "cow": ("蓝色小牛", "Grasp the blue cow"),
    "chick": ("黄色小鸡", "Grasp the yellow chick"),
    "tiger": ("红色小老虎", "Grasp the red tiger"),
}


def _step_title(tag: str, title: str) -> float:
    print("\n" + "=" * 64, flush=True)
    print(f"  {tag} {title}", flush=True)
    print("=" * 64, flush=True)
    return time.time()


def _step_ok(t0: float, title: str) -> None:
    print(f"  [OK] {title} ({time.time() - t0:.1f}s)", flush=True)


def run_restore_pose_fast(robot: GalbotRobot, speed: float = 0.70) -> None:
    """Step 2: 并发恢复 head/left_arm/right_arm + 同步张开 left_gripper (100mm) + 校验 leg。"""
    groups = ["head", "left_arm", "right_arm", "leg"]
    for g in groups:
        robot.start_controller(g)
    time.sleep(0.08)

    # 同步张开左右双夹爪到 100mm（Step 4 无需再重复张爪复位）
    for gname in ("left_gripper", "right_gripper"):
        try:
            robot.set_gripper_command(gname, 0.10, 0.10, 15.0, False)
        except Exception:
            pass

    results = {}

    def _move(grp: str):
        results[grp] = restore_mod.move_group(robot, grp, restore_mod.SAVED_POSE[grp], speed=speed, timeout=15.0)

    threads = [threading.Thread(target=_move, args=(g,)) for g in ("head", "left_arm", "right_arm")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    if not all(results.get(g, False) for g in ("head", "left_arm", "right_arm")):
        raise RuntimeError(f"上半身姿态恢复未全部成功: {results}")

    if not restore_mod.move_group(robot, "leg", restore_mod.SAVED_POSE["leg"], speed=0.35, timeout=15.0):
        raise RuntimeError("腿部姿态校验/恢复失败")


def run_visual_move_fast(
    robot: GalbotRobot,
    *,
    label: str,
    target_marker_id: str,
    target_rel_x: float,
    target_rel_y: float,
    search_dir_body: tuple,
    det: move_ab_mod.PureAruco4x4Detector,
    K: np.ndarray,
    D: np.ndarray,
    obj_pts: np.ndarray,
    cruise_speed: float = 0.30,
    align_max_speed: float = 0.35,
    pos_tol_m: float = 0.040,
    pre_backup_m: float = 0.0,
    stop_flag_fn=lambda: False,
) -> None:
    """Step 3 / Step 5: 复用已初始化的 robot 进行高速视觉优先横移与平滑闭环精对准。"""
    od0 = robot.get_odom()
    x0, y0 = float(od0["position"][0]), float(od0["position"][1])
    yaw0 = move_ab_mod.quat_to_yaw(*[float(v) for v in od0["orientation"]])

    print(
        f"▶ {label} | 目标标记: ArUco [{target_marker_id}] | 目标相对位姿: ({target_rel_x:.3f}, {target_rel_y:+.3f}) m | 巡航={cruise_speed:.2f}m/s",
        flush=True,
    )

    if pre_backup_m > 1e-4:
        move_ba_mod.step_back_odom(robot, dist_m=float(pre_backup_m), yaw_hold=yaw0, speed=0.22, cancel_fn=stop_flag_fn)
        if stop_flag_fn():
            move_ab_mod.stop_base_safe(robot)
            raise KeyboardInterrupt("用户中断")
        od_after = robot.get_odom()
        x0, y0 = float(od_after["position"][0]), float(od_after["position"][1])

    # 阶段 1：搜索直到连续 2 帧捕获目标 ArUco
    seen_hits = 0
    t0 = time.monotonic()
    while not stop_flag_fn():
        xy = move_ab_mod.get_marker_base_xy(robot, det, obj_pts, K, D, marker_id=target_marker_id)
        if xy is not None:
            seen_hits += 1
            move_ab_mod.stop_base_safe(robot)
            if seen_hits >= 2:
                print(f"✅ 已捕获目标标记 [{target_marker_id}]，切入高速视觉闭环对准！", flush=True)
                break
            time.sleep(0.03)
            continue

        seen_hits = 0
        od = robot.get_odom()
        cx, cy = float(od["position"][0]), float(od["position"][1])
        cyaw = move_ab_mod.quat_to_yaw(*[float(v) for v in od["orientation"]])
        if math.hypot(cx - x0, cy - y0) >= 3.5:
            move_ab_mod.stop_base_safe(robot)
            raise RuntimeError(f"{label} 搜索距离超限 (3.5m)，未见标记 [{target_marker_id}]")
        if time.monotonic() - t0 > 25.0:
            move_ab_mod.stop_base_safe(robot)
            raise RuntimeError(f"{label} 搜索超时，未见标记 [{target_marker_id}]")

        vx = cruise_speed * search_dir_body[0]
        vy = cruise_speed * search_dir_body[1]
        dyaw = move_ab_mod.wrap_angle(yaw0 - cyaw)
        wz = max(-0.40, min(0.40, 1.3 * dyaw)) if abs(dyaw) >= math.radians(1.2) else 0.0
        robot.set_base_velocity([vx, vy, 0.0], [0.0, 0.0, wz], 0.0)
        time.sleep(0.04)

    if stop_flag_fn():
        move_ab_mod.stop_base_safe(robot)
        raise KeyboardInterrupt("用户中断")

    # 阶段 2：高速视觉闭环精对准（远距 0.35 m/s，近距 <25cm 平滑线性减速防超调）
    t_align = time.monotonic()
    ema_ex, ema_ey = None, None
    last_target_odom = None
    settled = 0
    lost_since = None
    yaw_tol = math.radians(3.0)

    while not stop_flag_fn():
        now = time.monotonic()
        if now - t_align > 18.0:
            move_ab_mod.stop_base_safe(robot)
            raise RuntimeError(f"{label} 视觉精对准超时")

        xy = move_ab_mod.get_marker_base_xy(robot, det, obj_pts, K, D, marker_id=target_marker_id)
        if xy is None:
            if lost_since is None:
                lost_since = now
                move_ab_mod.stop_base_safe(robot)
            lost_dt = now - lost_since
            if last_target_odom is not None and ema_ex is not None and math.hypot(ema_ex, ema_ey) <= 0.20 and lost_dt >= 0.45:
                tx, ty = last_target_odom
                print(f"  [近距里程计接管] 标记 [{target_marker_id}] 在 {math.hypot(ema_ex, ema_ey)*100:.1f}cm 处离开视野，里程计闭环补齐...", flush=True)
                t_od = time.monotonic()
                while not stop_flag_fn():
                    od_c = robot.get_odom()
                    cx, cy = float(od_c["position"][0]), float(od_c["position"][1])
                    cyaw = move_ab_mod.quat_to_yaw(*[float(v) for v in od_c["orientation"]])
                    dx_w, dy_w = tx - cx, ty - cy
                    rx = dx_w * math.cos(cyaw) + dy_w * math.sin(cyaw)
                    ry = -dx_w * math.sin(cyaw) + dy_w * math.cos(cyaw)
                    rem = math.hypot(rx, ry)
                    dyaw_c = move_ab_mod.wrap_angle(yaw0 - cyaw)
                    if rem <= 0.015 and abs(dyaw_c) <= yaw_tol:
                        move_ab_mod.stop_base_safe(robot)
                        print(f"🎉 {label} 近距里程计接管到位！最终残留偏差 {rem*100:.1f} cm", flush=True)
                        return
                    if time.monotonic() - t_od > 4.0:
                        move_ab_mod.stop_base_safe(robot)
                        print(f"🎉 {label} 近距里程计补齐完成（残留 {rem*100:.1f} cm）", flush=True)
                        return
                    v_mag = min(0.08, max(0.03, 0.8 * rem))
                    wz_c = max(-0.35, min(0.35, 1.2 * dyaw_c)) if abs(dyaw_c) >= math.radians(1.2) else 0.0
                    robot.set_base_velocity([v_mag * (rx / max(rem, 1e-6)), v_mag * (ry / max(rem, 1e-6)), 0.0], [0.0, 0.0, wz_c], 0.0)
                    time.sleep(0.04)
                move_ab_mod.stop_base_safe(robot)
                raise KeyboardInterrupt("用户中断")
            if lost_dt > 8.0:
                move_ab_mod.stop_base_safe(robot)
                raise RuntimeError(f"{label} 视觉对准期间持续丢失标记 [{target_marker_id}] 超过 8s")
            if lost_dt >= 0.25:
                od_l = robot.get_odom()
                cyaw_l = move_ab_mod.quat_to_yaw(*[float(v) for v in od_l["orientation"]])
                dyaw_l = move_ab_mod.wrap_angle(yaw0 - cyaw_l)
                wz_l = max(-0.40, min(0.40, 1.2 * dyaw_l)) if abs(dyaw_l) >= math.radians(1.2) else 0.0
                reacq_spd = min(cruise_speed, 0.20)
                if ema_ex is not None and math.hypot(ema_ex, ema_ey) > 0.05:
                    dn = math.hypot(ema_ex, ema_ey)
                    vx_l, vy_l = reacq_spd * (ema_ex / dn), reacq_spd * (ema_ey / dn)
                else:
                    vx_l, vy_l = reacq_spd * search_dir_body[0], reacq_spd * search_dir_body[1]
                robot.set_base_velocity([vx_l, vy_l, 0.0], [0.0, 0.0, wz_l], 0.0)
            time.sleep(0.04)
            continue

        lost_since = None
        ex_raw = xy[0] - target_rel_x
        ey_raw = xy[1] - target_rel_y
        if ema_ex is None:
            ema_ex, ema_ey = ex_raw, ey_raw
        else:
            ema_ex = 0.75 * ex_raw + 0.25 * ema_ex
            ema_ey = 0.75 * ey_raw + 0.25 * ema_ey

        od = robot.get_odom()
        lx, ly = float(od["position"][0]), float(od["position"][1])
        cyaw = move_ab_mod.quat_to_yaw(*[float(v) for v in od["orientation"]])
        last_target_odom = (lx + ema_ex * math.cos(cyaw) - ema_ey * math.sin(cyaw), ly + ema_ex * math.sin(cyaw) + ema_ey * math.cos(cyaw))
        dyaw = move_ab_mod.wrap_angle(yaw0 - cyaw)
        err = math.hypot(ema_ex, ema_ey)
        print(f"  [视觉对准 {target_marker_id}] dX={ema_ex:+.3f}m dY={ema_ey:+.3f}m err={err*100:.1f}cm", flush=True)

        if err <= pos_tol_m and abs(dyaw) <= yaw_tol:
            settled += 1
            move_ab_mod.stop_base_safe(robot)
            if settled >= 2:
                print(f"🎉 {label} 完成并停稳！偏差 {err*100:.1f} cm", flush=True)
                return
            time.sleep(0.03)
            continue

        settled = 0
        # 远距全速，近距 < 0.25m 平滑限速防超调
        local_cap = align_max_speed if err >= 0.25 else max(0.08, align_max_speed * (err / 0.25))
        kp = 0.65 if err < 0.12 else 1.05
        vx, vy = kp * ema_ex, kp * ema_ey
        vn = math.hypot(vx, vy)
        if vn > local_cap:
            vx, vy = vx * local_cap / vn, vy * local_cap / vn
        elif err > pos_tol_m and 1e-4 < vn < 0.032:
            vx, vy = vx * 0.032 / vn, vy * 0.032 / vn
        wz = max(-0.40, min(0.40, 1.2 * dyaw)) if abs(dyaw) >= math.radians(1.2) else 0.0
        robot.set_base_velocity([vx, vy, 0.0], [0.0, 0.0, wz], 0.0)
        time.sleep(0.035)

    move_ab_mod.stop_base_safe(robot)
    raise KeyboardInterrupt("用户中断")


def main() -> int:
    parser = argparse.ArgumentParser(description="Galbot G1 单进程极速全流程玩偶抓取与交付（支持单只手递 / 多只依次放进篮子）")
    parser.add_argument("--doll", default=None, choices=["cow", "chick", "tiger"])
    parser.add_argument("--dolls", default=None, help="多只玩偶逗号分隔，例如 cow,chick 或 tiger,tiger")
    parser.add_argument("--delivery-mode", default="hand", choices=["hand", "basket"])
    parser.add_argument("--skip-restore", action="store_true")
    parser.add_argument("--max-retries", type=int, default=3)
    args = parser.parse_args()

    if args.dolls:
        doll_list = [d.strip().lower() for d in args.dolls.split(",") if d.strip()]
    elif args.doll:
        doll_list = [args.doll]
    else:
        raise SystemExit("❌ 必须提供 --doll 或 --dolls")
    for d in doll_list:
        if d not in DOLL_INSTRUCTIONS:
            raise SystemExit(f"❌ 无效玩偶类型: {d}")
    if len(doll_list) > 1:
        args.delivery_mode = "basket"
    doll_zh = " + ".join(DOLL_INSTRUCTIONS[d][0] for d in doll_list)
    stop_flag = False

    def _on_sig(signum, frame):
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    t_all = time.time()
    trt_holder = {"runner": None, "err": None}

    def _preload_trt():
        try:
            t_trt = time.time()
            trt_holder["runner"] = pose_mod.TrtPoseRunner(
                "/home/galbot/g1_tools/models/yolov8n-pose_fp16.engine", input_size=416
            )
            print(f"  [PRELOAD] TensorRT Pose Engine 已后台加载就绪 ({time.time() - t_trt:.1f}s)", flush=True)
        except Exception as exc:
            trt_holder["err"] = exc

    trt_thread = None
    if args.delivery_mode == "hand":
        trt_thread = threading.Thread(target=_preload_trt, daemon=True)
        trt_thread.start()

    t_init = _step_title("[INIT]", f"单次初始化 GalbotRobot SDK (目标: {doll_zh})")
    robot = GalbotRobot()
    ok_init = robot.init(
        {
            SensorType.HEAD_LEFT_CAMERA,
            SensorType.HEAD_RIGHT_CAMERA,
            SensorType.LEFT_ARM_CAMERA,
            SensorType.LEFT_ARM_DEPTH_CAMERA,
            SensorType.RIGHT_ARM_CAMERA,
            SensorType.RIGHT_ARM_DEPTH_CAMERA,
        }
    )
    if not ok_init:
        raise SystemExit("❌ GalbotRobot 联合初始化失败")

    try:
        time.sleep(0.20)
        bms = robot.get_bms_information()
        charging = bms.get("charging_status")
        soc = bms.get("battery_level", -1)
        print(f"🔋 电量: {soc:.1f}% | 充电状态: {charging}", flush=True)
        if charging is not False:
            raise RuntimeError("检测到机器人处于充电状态，拒绝运动")
        _step_ok(t_init, "单次 SDK + 5 相机初始化")

        # 立即启动姿态恢复（不等待相机内参就绪，大幅缩短锁单到开始起手的等待时间；恢复速度与动作保持不变）
        t0 = _step_title("[Step 2/7]", "并发快速恢复基准姿态 (1.15 rad/s) + 同步张开左夹爪")
        if not args.skip_restore:
            run_restore_pose_fast(robot, speed=1.15)
        _step_ok(t0, "恢复基准姿态与张爪")

        # 姿态恢复完成后再读取头部相机内参（此时相机流已完成预热，0ms 即可返回）
        intr = None
        for _ in range(25):
            cand = robot.get_camera_intrinsic(SensorType.HEAD_LEFT_CAMERA)
            if isinstance(cand, dict) and "K" in cand:
                intr = cand
                break
            time.sleep(0.15)
        if intr is None:
            raise RuntimeError("等待头部相机内参 (HEAD_LEFT_CAMERA) 超时，请检查相机流是否就绪")
        K = np.array(intr["K"], dtype=np.float64).reshape(3, 3)
        D = np.array(intr.get("D", [0, 0, 0, 0, 0]), dtype=np.float64)
        half = move_ab_mod.MARKER_SIZE_M * 0.5
        obj_pts = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]], dtype=np.float64)
        det = move_ab_mod.PureAruco4x4Detector()

        # 智能双臂单趟编排：
        # - 一牛+一鸡 -> 1趟：[左牛, 右鸡]
        # - 一虎+一鸡 -> 1趟：[左虎, 右鸡]
        # - 一牛+一虎 -> 1趟：[左牛, 右虎]
        # - 两只红虎  -> 1趟：[左虎, 右虎]
        # - 两只小牛  -> 2趟：[左牛], [左牛]
        # - 两只小鸡  -> 2趟：[右鸡], [右鸡]
        # - 单只小鸡  -> 1趟：[右鸡] (右手抓取 + 右手手递/入篮)
        def _plan_dual_arm_trips(dolls):
            if len(dolls) == 1:
                d = dolls[0]
                return [[(d, "right" if d == "chick" else "left")]]
            if len(dolls) == 2:
                a, b = dolls[0], dolls[1]
                s = {a, b}
                if s == {"cow", "chick"}:
                    return [[("cow", "left"), ("chick", "right")]]
                if s == {"tiger", "chick"}:
                    return [[("tiger", "left"), ("chick", "right")]]
                if s == {"cow", "tiger"}:
                    return [[("cow", "left"), ("tiger", "right")]]
                if a == "tiger" and b == "tiger":
                    return [[("tiger", "left"), ("tiger", "right")]]
                if a == "cow" and b == "cow":
                    return [[("cow", "left")], [("cow", "left")]]
                if a == "chick" and b == "chick":
                    return [[("chick", "right")], [("chick", "right")]]
            return [[(d, "right" if d == "chick" else "left")] for d in dolls]

        trips = _plan_dual_arm_trips(doll_list)
        total_items = len(doll_list)
        global_item_idx = 0
        # 新 A 点（对准中间托盘正中）实测 ArUco 34 目标坐标
        NEW_A_REL_X = 0.9378
        NEW_A_REL_Y = -0.1214

        for trip_idx, trip_pairs in enumerate(trips):
            trip_tag = f"[TRIP {trip_idx + 1}/{len(trips)}]"
            trip_desc = " + ".join(f"{DOLL_INSTRUCTIONS[d][0]}({arm}臂)" for d, arm in trip_pairs)
            print(f"\n>>> {trip_tag} 双臂协同趟次开始: {trip_desc}", flush=True)
            if trip_idx > 0:
                for _, arm in trip_pairs:
                    robot.set_gripper_command("right_gripper" if arm == "right" else "left_gripper", 0.10, 0.08, 15.0, False)
                time.sleep(0.2)

            t0 = _step_title("[Step 3/7]", f"{trip_tag} 先退 30cm + 高速 B -> A 横移 (新A点 ArUco 34, 0.30/0.35 m/s)")
            run_visual_move_fast(
                robot,
                label="B → A 横移",
                target_marker_id=move_ba_mod.TARGET_MARKER_ID,
                target_rel_x=NEW_A_REL_X,
                target_rel_y=NEW_A_REL_Y,
                search_dir_body=move_ba_mod.SEARCH_DIR_BODY,
                det=det, K=K, D=D, obj_pts=obj_pts,
                pre_backup_m=0.30,
                stop_flag_fn=lambda: stop_flag,
            )
            _step_ok(t0, f"{trip_tag} B -> A 横移到达新抓取位")

            # 按顺序执行本趟的左臂抓取 -> 立刻右臂抓取（双臂单趟抓两只！）
            grasped_in_trip = []
            for cur_doll, cur_arm in trip_pairs:
                global_item_idx += 1
                cur_zh, _ = DOLL_INSTRUCTIONS[cur_doll]
                tag_item = f"[{global_item_idx}/{total_items}]"
                print(f"\n>>> [ITEM {global_item_idx}/{total_items} START] doll={cur_doll} ({cur_zh}) arm={cur_arm} mode={args.delivery_mode}", flush=True)
                t0 = _step_title("[Step 4/7]", f"{tag_item} SAM3 视觉标定相对位姿抓取：{cur_zh} ({cur_arm}臂)")
                ok_grasp = calib_mod.run_calibrated_grasp(
                    robot=robot, task=cur_doll, arm=cur_arm, is_live=True,
                    max_retries=int(args.max_retries),
                    stop_flag_fn=lambda: stop_flag,
                )
                if not ok_grasp:
                    raise RuntimeError(f"视觉标定抓取未成功: item={global_item_idx}/{total_items} doll={cur_doll} arm={cur_arm}")
                print(f">>> [ITEM {global_item_idx}/{total_items} GRASPED] doll={cur_doll} ({cur_zh}) arm={cur_arm}", flush=True)
                _step_ok(t0, f"{tag_item} {cur_arm}臂抓取 {cur_zh}")
                grasped_in_trip.append((global_item_idx, cur_doll, cur_zh, cur_arm))

            t0 = _step_title("[Step 5/7]", f"{trip_tag} 先退 30cm + 高速 A -> B 横移 (ArUco 45, 0.30/0.35 m/s)")
            run_visual_move_fast(
                robot,
                label="A → B 横移",
                target_marker_id=move_ab_mod.TARGET_MARKER_ID,
                target_rel_x=move_ab_mod.TARGET_REL_X,
                target_rel_y=move_ab_mod.TARGET_REL_Y,
                search_dir_body=move_ab_mod.SEARCH_DIR_BODY,
                det=det, K=K, D=D, obj_pts=obj_pts,
                pre_backup_m=0.30,
                stop_flag_fn=lambda: stop_flag,
            )
            _step_ok(t0, f"{trip_tag} A -> B 横移到达交付位")

            for idx_num, cur_doll, cur_zh, cur_arm in grasped_in_trip:
                tag_item = f"[{idx_num}/{total_items}]"
                if args.delivery_mode == "basket":
                    t0 = _step_title("[Step 6/7]", f"{tag_item} SAM3 视觉自适应高空入篮 ({cur_arm}臂 -> 篮子)")
                    basket_mod.run_basket_place(
                        robot=robot, arm=cur_arm, is_live=True, use_vision=True,
                        speed=0.60, max_shift_cm=28.0, release_wait=0.65, post_lift_cm=5.0,
                        stop_flag_fn=lambda: stop_flag,
                    )
                    print(f">>> [ITEM {idx_num}/{total_items} PLACED_BASKET] doll={cur_doll} ({cur_zh}) arm={cur_arm}", flush=True)
                    _step_ok(t0, f"{tag_item} {cur_arm}臂放置进篮子")
                else:
                    t0 = _step_title("[Step 6/7]", f"{tag_item} {cur_arm}臂骨架视觉手递交付与力矩松爪")
                    if trt_thread is not None:
                        trt_thread.join()
                    if trt_holder["err"] is not None:
                        raise RuntimeError(f"TensorRT 引擎预加载失败: {trt_holder['err']}")
                    pose_mod.run_pose_delivery(
                        existing_robot=robot, existing_runner=trt_holder["runner"],
                        argv=["--arm", cur_arm, "--live", "--speed", "1.45", "--reach-lin-speed", "0.24", "--gesture-hold-s", "0.14", "--save-debug", ""],
                    )
                    print(f">>> [ITEM {idx_num}/{total_items} DELIVERED_HAND] doll={cur_doll} ({cur_zh}) arm={cur_arm}", flush=True)
                    _step_ok(t0, f"{tag_item} {cur_arm}臂视觉交付与松爪")

        print(f"\n🎉 [ORIN SINGLE-PROCESS DONE] {doll_zh} 核心执行总耗时 {time.time() - t_all:.1f}s", flush=True)
        return 0
    finally:
        try:
            move_ab_mod.stop_base_safe(robot)
        except Exception:
            pass
        if trt_holder["runner"] is not None:
            try:
                trt_holder["runner"].close()
            except Exception:
                pass
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()


if __name__ == "__main__":
    sys.exit(main())
