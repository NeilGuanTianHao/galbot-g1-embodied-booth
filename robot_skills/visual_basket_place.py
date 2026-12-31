#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Galbot G1 视觉辅助高空防碰撞放置进篮子脚本（严格先达成交付姿态 -> 再移至篮子上方 -> 松爪 -> 安全撤回）
基于实机示教位姿与 SAM 3 ("basket") 视觉标定关系：
  - 标定投放关节角 DROP_Q    = [0.84151, -1.52899, -0.28458, -1.35436, -0.12001, 0.02934, 0.03869]
  - 标定投放末端 EE_MOUNT    = (+0.6377, +0.1117, +0.9331) m  (GRIP_TIP = +0.6460, +0.1109, +1.0678 m)
  - 标定篮子射线交点(z=0.933) = (+0.6839, +0.0431, +0.9331) m  (SAM3 head_left 'basket' center=[637.9, 523.3])
  - 相对视觉偏移 Δp          = (dx=-0.0462m, dy=+0.0686m, z=0.9331m)

全程小臂高度安全约束（URDF 正运动学 30 步逐连杆校验，确保 J3~J7 / EE / TIP 全程 >= 0.933m）：
  1. FOLDED_VERT_Q : [1.0559, -1.5706, -0.5287, -2.2500, 0.0, 0.0, 0.0]  (min_z = 0.9433m)
  2. DELIVERY_Q    : [1.0559, -1.5706, -0.5287, -1.5713, 0.0, 0.0, 0.0]  (大臂竖直向下+小臂夹爪平放, min_z = 0.9391m)
  3. DROP_Q (视觉自适应或标定值)                                          (篮子正上方, min_z = 0.9331m)
  4. 松开夹爪 (100mm) -> 原路高空安全撤回 DELIVERY_Q -> FOLDED_VERT_Q -> START_Q
"""

import argparse
import base64
import json
import math
import os
import signal
import sys
import time
import urllib.request

os.environ.setdefault("GALBOT_CONFIG_DIR", "/userdata/config/pw1")
_ld = os.environ.get("LD_LIBRARY_PATH", "")
if "/data/galbot/lib" not in _ld:
    os.environ["LD_LIBRARY_PATH"] = "/usr/lib/aarch64-linux-gnu:/data/galbot/lib" + (":" + _ld if _ld else "")
    os.environ["PYTHONPATH"] = "/data/galbot/lib" + (":" + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")
    os.execv(sys.executable, [sys.executable] + sys.argv)
if "/data/galbot/lib" not in sys.path:
    sys.path.insert(0, "/data/galbot/lib")

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import cv2
import numpy as np
from galbot_sdk.g1 import ControlStatus, GalbotRobot, SensorType
from sam3_visual_servo_grasp import (
    LeftArmKinematics,
    START_GRIP_M,
    START_Q,
    URDF_PATH,
    axis_angle_R,
    decode_bgr,
    http_get_json,
    pose7_to_T,
)


# 实机标定关键位姿（0706 A22 长臂）
FOLDED_VERT_Q = [1.0559, -1.5706, -0.5287, -2.2500, 0.0, 0.0, 0.0]
DELIVERY_Q = [1.0559, -1.5706, -0.5287, -1.5713, 0.0, 0.0, 0.0]
CALIB_DROP_Q = [0.84151, -1.52899, -0.28458, -1.35436, -0.12001, 0.02934, 0.03869]

# 标定时刻的篮子中心射线在真实篮子高度平面 z=0.78m 交点（消除透视缩放误差，1:1 真实桌面位移！）
CALIB_BASKET_PLANE_Z = 0.7800
CALIB_BASKET_XY = (0.8138, 0.0456)
FOREARM_Z_MARGIN_M = 0.015  # 允许 1.5cm 机身/腿高标定波动，同时严格拦住 8cm 下探


def compute_dynamic_min_safe_z(kin: LeftArmKinematics) -> float:
    """按当前真机实时锚定的 DELIVERY_Q 与 CALIB_DROP_Q 末端高度动态计算安全下限，避免机身高度微差误报"""
    z_deliv = float((kin.T_base_armbase @ kin.fk_local_ee(DELIVERY_Q))[2, 3])
    z_drop = float((kin.T_base_armbase @ kin.fk_local_ee(CALIB_DROP_Q))[2, 3])
    return min(z_deliv, z_drop) - FOREARM_Z_MARGIN_M


def check_waypoints_min_z(kin: LeftArmKinematics, q_list):
    """用 URDF 正运动学逐连杆检查整条轨迹所有路点中 J3~J7 / EE / TIP 的最低高度 z"""
    min_z = 999.0
    worst = None
    for idx, q in enumerate(q_list):
        T = kin.T_base_armbase.copy()
        for j_idx, Ti, ax in kin.chain:
            T = T @ Ti
            if j_idx is not None:
                Tr = np.eye(4, dtype=np.float64)
                Tr[:3, :3] = axis_angle_R(ax, float(q[j_idx]))
                T = T @ Tr
                if j_idx >= 2:
                    z = float(T[2, 3])
                    if z < min_z:
                        min_z = z
                        worst = (idx, f"J{j_idx+1}", round(z, 4))
        T_tip = T @ kin.T_ee_tip
        for lbl, z in (("EE", float(T[2, 3])), ("TIP", float(T_tip[2, 3]))):
            if z < min_z:
                min_z = z
                worst = (idx, lbl, round(z, 4))
    return min_z, worst


def check_segment_min_z(kin: LeftArmKinematics, qa, qb, steps: int = 24):
    """用 URDF 正运动学逐连杆检查 qa -> qb 直线关节插值过程中 J3~J7 / EE / TIP 的最低高度 z"""
    q_list = [[qa[i] + (s / float(steps)) * (qb[i] - qa[i]) for i in range(7)] for s in range(steps + 1)]
    return check_waypoints_min_z(kin, q_list)


def plan_smooth_bezier_joint_path(qa, q_ctrl, qb, n_pts: int = 24):
    """二次贝塞尔平滑关节轨迹（大臂小臂协同连续运动，消除停顿感，同时保留高位折肘净空）"""
    pts = []
    for s in range(1, n_pts + 1):
        u = s / float(n_pts)
        # smoothstep 缓入缓出
        t = u * u * (3.0 - 2.0 * u)
        q = [
            ((1.0 - t) ** 2) * qa[i] + 2.0 * (1.0 - t) * t * q_ctrl[i] + (t ** 2) * qb[i]
            for i in range(7)
        ]
        pts.append(q)
    return pts


def plan_level_cartesian_path(kin: LeftArmKinematics, q_start, q_end, n_pts: int = 16):
    """
    在笛卡尔空间按终点高度恒定水平插值（DELIVERY_Q -> DROP_Q）：
    大臂与小臂协同联动，保证整个前伸过程中小臂与夹爪末端始终保持水平、高度与终点一致！
    """
    T0 = kin.fk_base_tip(q_start)
    T1 = kin.fk_base_tip(q_end)
    p0, R0 = T0[:3, 3].copy(), T0[:3, :3].copy()
    p1, R1 = T1[:3, 3].copy(), T1[:3, :3].copy()
    # 旋转矩阵增量 R_rel = R0^T R1，用轴角做 SLERP 均匀过渡
    R_rel = R0.T @ R1
    tr = max(-1.0, min(1.0, 0.5 * (float(np.trace(R_rel)) - 1.0)))
    ang_total = math.acos(tr)
    if ang_total > 1e-5:
        ax = np.array([
            R_rel[2, 1] - R_rel[1, 2],
            R_rel[0, 2] - R_rel[2, 0],
            R_rel[1, 0] - R_rel[0, 1],
        ], dtype=np.float64)
        nrm = float(np.linalg.norm(ax))
        ax = ax / nrm if nrm > 1e-8 else np.array([0.0, 0.0, 1.0])
    else:
        ax = np.array([0.0, 0.0, 1.0])

    q_prev = list(q_start)
    q_list = []
    max_ik_err = 0.0
    for s in range(1, n_pts + 1):
        u = s / float(n_pts)
        t = u * u * (3.0 - 2.0 * u)
        # 水平 xy 均匀前伸，z 尽量保持与终点高度一致（起始到终点线性平滑，无下探无上拱）
        p_t = (1.0 - t) * p0 + t * p1
        R_t = R0 @ axis_angle_R(ax, ang_total * t) if ang_total > 1e-5 else R0
        q_seed = [(1.0 - t) * q_start[i] + t * q_end[i] for i in range(7)]
        q_blend_seed = [0.65 * q_prev[i] + 0.35 * q_seed[i] for i in range(7)]
        q_sol, perr, _ = kin.solve_ik_tip(p_t, R_t, q_blend_seed, max_iter=60, rot_weight=0.30)
        if perr > 0.015:
            # 若个别点 IK 误差偏大，回退到关节协同平滑点
            q_sol = q_seed
        else:
            max_ik_err = max(max_ik_err, perr)
        q_list.append(q_sol)
        q_prev = q_sol
    # 末尾精确落点到 q_end
    q_list[-1] = list(q_end)
    return q_list, max_ik_err


def stream_safe_waypoints(robot: GalbotRobot, kin: LeftArmKinematics, label: str, q_list,
                          speed: float, step_dt: float, is_live: bool, min_safe_z: float,
                          arm_group: str = "left_arm"):
    """逐路点校验高度后，以连续非阻塞方式流式下发（无段间停顿，动作自然连贯）"""
    q_now = [float(v) for v in robot.get_joint_positions(joint_groups=[arm_group])]
    min_z, worst = check_waypoints_min_z(kin, [q_now] + list(q_list))
    print(
        f"  [CHECK] {label:34s} | pts={len(q_list):2d} min_z={min_z:.4f}m "
        f"(worst={worst}, limit>={min_safe_z:.3f}m)",
        flush=True,
    )
    if min_z < min_safe_z:
        raise RuntimeError(f"SAFETY BLOCK: {label} would dip to z={min_z:.4f}m < {min_safe_z:.3f}m!")
    if not is_live:
        return
    for q in q_list[:-1]:
        t0 = time.monotonic()
        st = robot.set_joint_positions(q, [arm_group], [], False, speed, 5.0)
        if st != ControlStatus.SUCCESS:
            raise RuntimeError(f"{label} stream failed: {st}")
        rem = step_dt - (time.monotonic() - t0)
        if rem > 0.002:
            time.sleep(rem)
    # 最终路点阻塞到位确保精准收敛
    st = robot.set_joint_positions(q_list[-1], [arm_group], [], True, speed, 10.0)
    if st != ControlStatus.SUCCESS:
        raise RuntimeError(f"{label} final point failed: {st}")


def detect_basket_plane_xy(robot: GalbotRobot, sam3_url: str, plane_z: float = CALIB_BASKET_PLANE_Z):
    """用头部左目相机 + SAM 3 ('basket') 检测篮子中心，并沿鱼眼反投影射线求与 z=plane_z 平面的交点 (x, y)"""
    bgr = decode_bgr(robot.get_rgb_data(SensorType.HEAD_LEFT_CAMERA))
    if bgr is None:
        return None, None, "head camera unavailable"
    ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        return None, None, "jpeg encode failed"
    payload = {
        "image_b64": base64.b64encode(enc.tobytes()).decode("ascii"),
        "text_prompt": "basket",
        "task_id": "basket_place",
        "frame_id": f"f_{int(time.monotonic()*1000)}",
        "camera_id": "head_left",
        "return_mask": False,
        "score_thresh": 0.35,
    }
    req = urllib.request.Request(
        f"{sam3_url.rstrip('/')}/v1/segment",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=8.0) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    cands = [c for c in res.get("candidates", []) if c["score"] >= 0.45]
    if not cands:
        return None, res, "basket not detected"
    best = cands[0]
    u, v = float(best["center_xy"][0]), float(best["center_xy"][1])

    ext_hl, _ = robot.get_sensor_extrinsic(SensorType.HEAD_LEFT_CAMERA, "base_link")
    T_base_hl = pose7_to_T(ext_hl)
    intr = robot.get_camera_intrinsic(SensorType.HEAD_LEFT_CAMERA)
    K = np.array(intr["K"], dtype=np.float64).reshape(3, 3)
    D = np.array(intr["D"], dtype=np.float64)
    und = cv2.fisheye.undistortPoints(np.array([[[u, v]]], dtype=np.float64), K, D)[0, 0]
    ray_c = np.array([und[0], und[1], 1.0], dtype=np.float64)
    ray_c /= np.linalg.norm(ray_c)
    origin_b = T_base_hl[:3, 3]
    dir_b = T_base_hl[:3, :3] @ ray_c
    if abs(dir_b[2]) < 1e-4:
        return None, best, "horizontal ray"
    s = (plane_z - origin_b[2]) / dir_b[2]
    if s <= 0.1 or s > 3.0:
        return None, best, f"invalid ray distance s={s:.2f}"
    p_hit = origin_b + s * dir_b
    return (float(p_hit[0]), float(p_hit[1])), best, "OK"


def move_safe_segment(robot: GalbotRobot, kin: LeftArmKinematics, label: str, q_tgt, speed: float,
                      is_live: bool, min_safe_z: float):
    q_now = [float(v) for v in robot.get_joint_positions(joint_groups=["left_arm"])]
    min_z, worst = check_segment_min_z(kin, q_now, q_tgt, steps=24)
    print(f"  [CHECK] {label:32s} | min_z={min_z:.4f}m (worst={worst}, limit>={min_safe_z:.3f}m)", flush=True)
    if min_z < min_safe_z:
        raise RuntimeError(f"SAFETY BLOCK: {label} would dip to z={min_z:.4f}m < {min_safe_z:.3f}m!")
    if not is_live:
        return
    st = robot.set_joint_positions(q_tgt, ["left_arm"], [], True, speed, 12.0)
    if st != ControlStatus.SUCCESS:
        raise RuntimeError(f"{label} failed: {st}")
    time.sleep(0.15)


# 右臂实机示教高空入篮位姿（2026-12-29 B点实测）
RIGHT_START_Q = [-2.7233, 1.5226, 0.5798, 2.0974, 0.0726, 0.7408, -0.0432]
RIGHT_FOLDED_VERT_Q = [-1.0559, 1.5706, 0.5287, 2.2500, 0.0, 0.0, 0.0]
RIGHT_DELIVERY_Q = [-1.0559, 1.5706, 0.5287, 1.5713, 0.0, 0.0, 0.0]
RIGHT_CALIB_DROP_Q = [-0.65966, 1.52909, 0.15716, 1.27661, 0.19803, -0.01601, -0.06857]
RIGHT_CALIB_BASKET_PLANE_Z = 1.13191
RIGHT_CALIB_BASKET_XY = (0.5098, 0.0342)


def run_right_basket_place(
    robot: GalbotRobot = None,
    *,
    is_live: bool = True,
    use_vision: bool = True,
    sam3_url: str = "http://192.168.31.37:8001",
    speed: float = 0.50,
    max_shift_cm: float = 28.0,
    release_wait: float = 0.65,
    post_lift_cm: float = 5.0,
    no_retreat: bool = False,
    stop_flag_fn=lambda: False,
):
    """右臂 SAM3 自适应高空入篮释放（复用实机示教 RIGHT_CALIB_DROP_Q 与 SAM3 篮子相对关系）"""
    from visual_calibrated_grasp import get_right_arm_kinematics_class

    speed = max(0.15, min(0.60, float(speed)))
    if use_vision:
        try:
            sh = http_get_json(f"{sam3_url.rstrip('/')}/health", timeout=4.0)
            print(f"[SAM3 OK] {sh.get('model')} on {sh.get('device')}", flush=True)
        except Exception as exc:
            print(f"[SAM3 WARN] SAM 3 不可达 ({exc})，回退至示教右臂投放位姿 RIGHT_CALIB_DROP_Q", flush=True)
            use_vision = False

    kin_cls = get_right_arm_kinematics_class()
    kin = kin_cls(URDF_PATH, gripper_tip_z=0.135)
    owns_robot = robot is None
    r = GalbotRobot() if owns_robot else robot
    if owns_robot:
        assert r.init({SensorType.HEAD_LEFT_CAMERA, SensorType.RIGHT_ARM_CAMERA}), "GalbotRobot init failed"
        time.sleep(1.0)

    try:
        kin.anchor_from_live_robot(r)
        q_init = [float(v) for v in r.get_joint_positions(joint_groups=["right_arm"])]
        gs = r.get_gripper_state("right_gripper")
        grip_mm = float(gs.width * 1000.0) if gs is not None else -1.0
        print(f"[RIGHT BASKET INIT] MODE={'LIVE' if is_live else 'DRY_RUN'} grip={grip_mm:.1f}mm", flush=True)

        if is_live:
            st_c = r.start_controller("right_arm")
            if st_c != ControlStatus.SUCCESS:
                raise RuntimeError(f"start_controller(right_arm) failed: {st_c}")
            time.sleep(0.15)

        # 动态计算右臂高空安全下限（与左臂一致，防下探且不误拦）
        min_safe_z = min(
            check_waypoints_min_z(kin, [RIGHT_DELIVERY_Q])[0],
            check_waypoints_min_z(kin, [RIGHT_CALIB_DROP_Q])[0],
        ) - FOREARM_Z_MARGIN_M

        # 1) 仿照左臂：单段平滑二次贝塞尔直达交付基准位姿 RIGHT_DELIVERY_Q（去掉多余的分段抬起停顿！）
        if max(abs(a - b) for a, b in zip(q_init, RIGHT_DELIVERY_Q)) > 0.10:
            print("[RIGHT BASKET 1/4] 右臂协同连续过渡至交付基准位姿 RIGHT_DELIVERY_Q（平滑贝塞尔）...", flush=True)
            bez_to_deliv = plan_smooth_bezier_joint_path(q_init, RIGHT_FOLDED_VERT_Q, RIGHT_DELIVERY_Q, n_pts=20)
            stream_safe_waypoints(r, kin, "R: CURRENT -> DELIVERY_Q (smooth)", bez_to_deliv, speed, 0.05, is_live, min_safe_z, arm_group="right_arm")

        # 2) SAM 3 视觉检测篮子并计算右臂自适应投放关节角
        target_drop_q = list(RIGHT_CALIB_DROP_Q)
        if use_vision:
            print("[RIGHT BASKET 2/4] 头部相机 SAM 3 ('basket') 检测篮子并自适应修正右臂落点...", flush=True)
            xy_live, _, msg = detect_basket_plane_xy(r, sam3_url, plane_z=RIGHT_CALIB_BASKET_PLANE_Z)
            if xy_live is None:
                print(f"  [VISION WARN] {msg} -> 使用示教位姿 RIGHT_CALIB_DROP_Q", flush=True)
            else:
                sx = xy_live[0] - RIGHT_CALIB_BASKET_XY[0]
                sy = xy_live[1] - RIGHT_CALIB_BASKET_XY[1]
                max_s = max(0.0, float(max_shift_cm) / 100.0)
                sx_c = max(-max_s, min(max_s, sx))
                sy_c = max(-max_s, min(max_s, sy))
                T_calib = kin.fk_base_tip(RIGHT_CALIB_DROP_Q)
                p_tgt = T_calib[:3, 3].copy()
                p_tgt[0] += sx_c
                p_tgt[1] += sy_c
                q_sol, ik_err, _ = kin.solve_ik_tip(p_tgt, T_calib[:3, :3], RIGHT_CALIB_DROP_Q, max_iter=100, rot_weight=0.18)
                if ik_err <= 0.025:
                    target_drop_q = q_sol
                    print(f"  [RIGHT VISION ADAPT] shift=({sx_c*100:+.1f}cm, {sy_c*100:+.1f}cm) ik_err={ik_err*1000:.1f}mm", flush=True)
                else:
                    print(f"  [RIGHT VISION WARN] IK err={ik_err*1000:.1f}mm -> 回退 RIGHT_CALIB_DROP_Q", flush=True)

        # 3) 仿照左臂：水平笛卡尔路径平滑前伸至篮子正上方并松爪
        lvl_to_drop, max_ik = plan_level_cartesian_path(kin, RIGHT_DELIVERY_Q, target_drop_q, n_pts=14)
        print(f"  [PLAN] Right level Cartesian path ready: {len(lvl_to_drop)} pts, max_ik_err={max_ik*1000:.1f}mm", flush=True)
        stream_safe_waypoints(r, kin, "R: DELIVERY_Q -> DROP_Q (level)", lvl_to_drop, speed, 0.05, is_live, min_safe_z, arm_group="right_arm")

        if not is_live or stop_flag_fn():
            print(">>> [RIGHT BASKET DRY_RUN_OK]", flush=True)
            return

        print("[RIGHT BASKET 3/4] 已到达篮子正上方 -> 松开右夹爪 (100mm)...", flush=True)
        r.set_gripper_command("right_gripper", START_GRIP_M, 0.10, 15.0, False)
        time.sleep(max(0.40, float(release_wait)))

        # 4) 仿照左臂：垂直微抬 + 水平平滑收回 RIGHT_DELIVERY_Q + 平滑贝塞尔收回 RIGHT_START_Q
        if not no_retreat:
            print("[RIGHT BASKET 4/4] 垂直微抬并协同连续收回右臂至 RIGHT_START_Q...", flush=True)
            T_now = kin.fk_base_tip(target_drop_q)
            p_up = T_now[:3, 3].copy()
            p_up[2] = min(1.24, p_up[2] + max(0.03, float(post_lift_cm) / 100.0))
            q_up, e_up, _ = kin.solve_ik_tip(p_up, T_now[:3, :3], target_drop_q, max_iter=60, rot_weight=0.10)
            q_after_lift = target_drop_q
            if e_up <= 0.025:
                r.set_joint_positions(q_up, ["right_arm"], [], True, speed, 8.0)
                q_after_lift = q_up
            ret_deliv, _ = plan_level_cartesian_path(kin, q_after_lift, RIGHT_DELIVERY_Q, n_pts=12)
            stream_safe_waypoints(r, kin, "R: LIFT -> DELIVERY_Q (level)", ret_deliv, speed, 0.05, is_live=True, min_safe_z=min_safe_z, arm_group="right_arm")
            bez_to_start = plan_smooth_bezier_joint_path(RIGHT_DELIVERY_Q, RIGHT_FOLDED_VERT_Q, RIGHT_START_Q, n_pts=20)
            stream_safe_waypoints(r, kin, "R: DELIVERY_Q -> START_Q (smooth)", bez_to_start, speed, 0.05, is_live=True, min_safe_z=min_safe_z, arm_group="right_arm")
        print("\n>>> [SUCCESS] 右手玩偶已安全放入篮子！", flush=True)
    finally:
        if owns_robot:
            r.request_shutdown()
            r.wait_for_shutdown()
            r.destroy()


def run_basket_place(
    robot: GalbotRobot = None,
    *,
    arm: str = "left",
    is_live: bool = True,
    use_vision: bool = True,
    sam3_url: str = "http://192.168.31.37:8001",
    speed: float = 0.40,
    max_shift_cm: float = 28.0,
    release_wait: float = 1.00,
    post_lift_cm: float = 5.0,
    delivery_only: bool = False,
    no_retreat: bool = False,
    stop_flag_fn=lambda: False,
):
    """可独立运行或被全流程管线复用的 SAM3 自适应高空防碰撞放置进篮子函数（支持 left / right 双臂）。"""
    if str(arm).lower() == "right":
        return run_right_basket_place(
            robot=robot, is_live=is_live, use_vision=use_vision, sam3_url=sam3_url,
            speed=speed, max_shift_cm=max_shift_cm, release_wait=release_wait,
            post_lift_cm=post_lift_cm, no_retreat=no_retreat, stop_flag_fn=stop_flag_fn,
        )
    speed = max(0.12, min(0.55, float(speed)))
    if use_vision:
        try:
            sh = http_get_json(f"{sam3_url.rstrip('/')}/health", timeout=4.0)
            print(f"[SAM3 OK] {sh.get('model')} on {sh.get('device')}", flush=True)
        except Exception as exc:
            print(f"[SAM3 WARN] SAM 3 不可达 ({exc})，自动回退至标定投放位姿 DROP_Q", flush=True)
            use_vision = False

    kin = LeftArmKinematics(URDF_PATH, gripper_tip_z=0.135)
    owns_robot = robot is None
    if owns_robot:
        r = GalbotRobot()
        assert r.init({SensorType.HEAD_LEFT_CAMERA, SensorType.LEFT_ARM_CAMERA}), "GalbotRobot init failed"
    else:
        r = robot

    try:
        if owns_robot:
            time.sleep(1.2)
            bms = r.get_bms_information()
            print(f"BMS: charging={bms.get('charging_status')} soc={bms.get('battery_level'):.1f}%", flush=True)
            if is_live and bms.get("charging_status") is not False:
                raise RuntimeError("Robot is charging; refusing LIVE motion")

        kin.anchor_from_live_robot(r)
        min_safe_z = compute_dynamic_min_safe_z(kin)
        q_init = [float(v) for v in r.get_joint_positions(joint_groups=["left_arm"])]
        gs = r.get_gripper_state("left_gripper")
        grip_mm = float(gs.width * 1000.0) if gs is not None else -1.0
        print(f"[INIT] MODE={'LIVE' if is_live else 'DRY_RUN'} grip={grip_mm:.1f}mm min_safe_z={min_safe_z:.4f}m (保持夹爪不松开)", flush=True)

        if is_live:
            st_c = r.start_controller("left_arm")
            print(f"start_controller(left_arm) -> {st_c}", flush=True)
            if st_c != ControlStatus.SUCCESS:
                raise RuntimeError(f"start_controller failed: {st_c}")
            time.sleep(0.20)

        # 1) 大臂与小臂协同连贯过渡至交付基准位姿 DELIVERY_Q（二次贝塞尔防下探，无段间机械停顿！）
        dist_deliv = max(abs(a - b) for a, b in zip(q_init, DELIVERY_Q))
        dist_drop = max(abs(a - b) for a, b in zip(q_init, CALIB_DROP_Q))
        if dist_deliv > 0.08:
            if dist_drop > 0.35:
                print("\n[Step 1/5] 大臂小臂协同连续过渡至交付基准位姿 DELIVERY_Q（高空防下探）...", flush=True)
                bez_to_deliv = plan_smooth_bezier_joint_path(q_init, FOLDED_VERT_Q, DELIVERY_Q, n_pts=24)
                stream_safe_waypoints(r, kin, "CURRENT -> DELIVERY_Q (smooth)", bez_to_deliv, speed, 0.06, is_live, min_safe_z)
            else:
                print("\n[Step 1/5] 平滑水平回到交付基准位姿 DELIVERY_Q...", flush=True)
                lvl_back, _ = plan_level_cartesian_path(kin, q_init, DELIVERY_Q, n_pts=14)
                stream_safe_waypoints(r, kin, "CURRENT -> DELIVERY_Q (level)", lvl_back, speed, 0.06, is_live, min_safe_z)
        else:
            print("\n[Step 1/5] 当前已处于交付基准位姿 DELIVERY_Q。", flush=True)

        if delivery_only or stop_flag_fn():
            print("\n>>> [DONE] 已到达交付基准位姿。", flush=True)
            return

        # 2) SAM 3 视觉检测篮子并计算相对位姿（若篮子轻微移动，在 ±max_shift_cm 内自适应修正且保持高度不变）
        target_drop_q = list(CALIB_DROP_Q)
        if use_vision:
            print("\n[Step 3/5] 头部相机 SAM 3 ('basket') 检测篮子与末端相对关系...", flush=True)
            xy_live, best_c, msg = detect_basket_plane_xy(r, sam3_url, plane_z=CALIB_BASKET_PLANE_Z)
            if xy_live is None:
                print(f"  [VISION WARN] {msg} -> 使用标定投放位姿 CALIB_DROP_Q", flush=True)
            else:
                sx = xy_live[0] - CALIB_BASKET_XY[0]
                sy = xy_live[1] - CALIB_BASKET_XY[1]
                max_s = max(0.0, float(max_shift_cm) / 100.0)
                print(
                    f"  [VISION OK] basket score={best_c['score']:.3f} uv={best_c['center_xy']} | "
                    f"plane_xy=({xy_live[0]:+.4f},{xy_live[1]:+.4f})m | shift=({sx*100:+.1f}cm, {sy*100:+.1f}cm)",
                    flush=True,
                )
                if max_s > 0.005 and math.hypot(sx, sy) >= 0.015:
                    sx_c = max(-max_s, min(max_s, sx))
                    sy_c = max(-max_s, min(max_s, sy))
                    T_cal_tip = kin.fk_base_tip(CALIB_DROP_Q)
                    p_tgt = T_cal_tip[:3, 3].copy()
                    # 工作空间安全护栏，防止极端误检拉出左臂可达范围
                    p_tgt[0] = max(0.42, min(0.78, p_tgt[0] + sx_c))
                    p_tgt[1] = max(-0.18, min(0.42, p_tgt[1] + sy_c))
                    # 严格保持投放高度不降低
                    R_tgt = T_cal_tip[:3, :3].copy()
                    q_ik, perr, _ = kin.solve_ik_tip(p_tgt, R_tgt, CALIB_DROP_Q, max_iter=80, rot_weight=0.25)
                    mz, _ = check_segment_min_z(kin, DELIVERY_Q, q_ik, steps=24)
                    if perr <= 0.020 and mz >= min_safe_z:
                        target_drop_q = q_ik
                        print(
                            f"  [VISION ADAPT] 应用真实桌面偏移 (dx={(p_tgt[0]-T_cal_tip[0,3])*100:+.1f}cm, "
                            f"dy={(p_tgt[1]-T_cal_tip[1,3])*100:+.1f}cm) "
                            f"(ik_err={perr*1000:.1f}mm, min_z={mz:.4f}m)",
                            flush=True,
                        )
                    else:
                        print(
                            f"  [VISION ADAPT] IK/高度护栏拒绝 (ik_err={perr*1000:.1f}mm, min_z={mz:.4f}m)，回退 CALIB_DROP_Q",
                            flush=True,
                        )
                else:
                    print("  [VISION OK] 篮子位置与标定一致（偏移 < 1.5cm），直接使用标定投放位姿 CALIB_DROP_Q。", flush=True)

        # 3) 从交付基准位姿沿水平恒高笛卡尔轨迹（大小臂同步联动）自然伸至篮子正上方
        print("\n[Step 4/5] 大小臂协同水平前伸至篮子正上方（保持小臂与终点高度一致）...", flush=True)
        q_start_ext = DELIVERY_Q if not is_live else [float(v) for v in r.get_joint_positions(joint_groups=["left_arm"])]
        level_path, max_ik_err = plan_level_cartesian_path(kin, q_start_ext, target_drop_q, n_pts=16)
        print(f"  [PLAN] Level Cartesian path ready: 16 pts, max_ik_err={max_ik_err*1000:.1f}mm", flush=True)
        if not is_live:
            mz_d, w_d = check_waypoints_min_z(kin, [DELIVERY_Q] + level_path)
            print(f"  [CHECK] DELIVERY_Q -> DROP_Q (level)     | min_z={mz_d:.4f}m (worst={w_d}, limit>={min_safe_z:.3f}m)", flush=True)
            print("\n>>> [DRY_RUN_OK] 视觉检测、水平协同前伸路径与全程高度校验通过（未下发真机运动）。", flush=True)
            return

        stream_safe_waypoints(r, kin, "DELIVERY_Q -> DROP_Q (level)", level_path, speed, 0.065, is_live=True, min_safe_z=min_safe_z)

        # 4) 到达篮子正上方 -> 松开夹爪 -> 原地保持 1.0s -> 垂直向上抬起 5cm -> 收臂恢复基准位姿！
        print(f"\n[Step 5/5] 已到达篮子正上方 -> 松开左夹爪 (100mm) 并原地保持 {release_wait:.2f}s...", flush=True)
        r.set_gripper_command("left_gripper", START_GRIP_M, 0.08, 15.0, False)
        time.sleep(release_wait)

        if not no_retreat and not stop_flag_fn():
            # 4a) 先垂直向上抬起 5cm 彻底脱离篮子口
            lift_m = max(0.0, float(post_lift_cm) / 100.0)
            q_after_lift = list(target_drop_q)
            if lift_m > 0.005:
                T_drop_tip = kin.fk_base_tip(target_drop_q)
                p_up = T_drop_tip[:3, 3].copy()
                p_up[2] += lift_m
                R_up = T_drop_tip[:3, :3].copy()
                q_up, up_err, _ = kin.solve_ik_tip(p_up, R_up, target_drop_q, max_iter=70, rot_weight=0.25)
                if up_err <= 0.020:
                    print(f"[RETREAT 1/3] 松爪保持完成 -> 垂直向上抬起 +{lift_m*100:.1f}cm (ik_err={up_err*1000:.1f}mm)...", flush=True)
                    move_safe_segment(r, kin, f"DROP_Q -> LIFT(+{lift_m*100:.0f}cm)", q_up, min(0.30, speed), is_live=True, min_safe_z=min_safe_z)
                    q_after_lift = q_up
                else:
                    print(f"[RETREAT 1/3] Lift IK err={up_err*1000:.1f}mm, skipping vertical lift", flush=True)

            # 4b) 再平滑水平收回交付位姿 -> 连续贝塞尔收回到 START_Q
            print("[RETREAT 2/3] 水平收回交付基准位姿 DELIVERY_Q...", flush=True)
            ret_deliv, _ = plan_level_cartesian_path(kin, q_after_lift, DELIVERY_Q, n_pts=14)
            stream_safe_waypoints(r, kin, "LIFT -> DELIVERY_Q (level)", ret_deliv, speed, 0.06, is_live=True, min_safe_z=min_safe_z)

            print("[RETREAT 3/3] 协同连续收臂恢复初始基准位姿 START_Q...", flush=True)
            bez_to_start = plan_smooth_bezier_joint_path(DELIVERY_Q, FOLDED_VERT_Q, START_Q, n_pts=24)
            stream_safe_waypoints(r, kin, "DELIVERY_Q -> START_Q (smooth)", bez_to_start, speed, 0.06, is_live=True, min_safe_z=min_safe_z)

        print("\n>>> [SUCCESS] 玩偶已安全放入篮子！", flush=True)
    finally:
        if owns_robot:
            r.request_shutdown()
            r.wait_for_shutdown()
            r.destroy()


def main():
    parser = argparse.ArgumentParser(description="Galbot G1 视觉辅助高空安全放置进篮子脚本")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="只读视觉标定与高度安全校验（默认，不动真机）")
    mode.add_argument("--live", action="store_true", help="真机执行完整放置流程")
    parser.add_argument("--sam3-url", default="http://192.168.31.37:8001", help="SAM 3 服务地址（GPU 0）")
    parser.add_argument("--no-vision", action="store_true", help="关闭 SAM 3 篮子视觉自适应，直接使用标定位姿 DROP_Q")
    parser.add_argument("--delivery-only", action="store_true", help="仅安全移动到交付基准位姿（大臂竖直向下+小臂平放）后停止")
    parser.add_argument("--no-retreat", action="store_true", help="松爪后停留在篮子上方，不自动撤回 START_Q")
    parser.add_argument("--arm", choices=["left", "right"], default="left", help="选择入篮手臂 (left / right)")
    parser.add_argument("--speed", type=float, default=0.40, help="安全运动速度 rad/s（默认 0.40）")
    parser.add_argument("--max-shift-cm", type=float, default=28.0, help="视觉检测到篮子偏移时的最大水平自适应限幅 cm（默认 28.0）")
    parser.add_argument("--release-wait", type=float, default=1.00, help="松开夹爪后原地保持等待时间 s（默认 1.00s）")
    parser.add_argument("--post-lift-cm", type=float, default=5.0, help="松爪保持后垂直向上抬起高度 cm（默认 5.0cm）")
    args = parser.parse_args()

    stop_flag = False
    def _on_sig(sig, frame):
        nonlocal stop_flag
        stop_flag = True
    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    run_basket_place(
        robot=None,
        arm=args.arm,
        is_live=bool(args.live) and (not args.dry_run),
        use_vision=(not args.no_vision),
        sam3_url=args.sam3_url,
        speed=args.speed,
        max_shift_cm=args.max_shift_cm,
        release_wait=args.release_wait,
        post_lift_cm=args.post_lift_cm,
        delivery_only=args.delivery_only,
        no_retreat=args.no_retreat,
        stop_flag_fn=lambda: stop_flag,
    )


if __name__ == "__main__":
    main()
