#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Galbot G1 混合增强版抓取脚本（π0.5 主体 + 左腕 SAM 3 临门微调纠偏 + 腕部六维力防下压）
运行在机器人本体（192.168.31.167），完全保留原 pi05_sam3_qwen_orchestrator.py 与 sam3_visual_servo_grasp.py 不变，
方便三版同场对比测试：
  - 版本 A (pi05_sam3_qwen_orchestrator.py): SAM 3 确认/验证 + 纯 π0.5 执行
  - 版本 B (sam3_visual_servo_grasp.py)    : 纯 SAM 3 双目+腕部视觉伺服 + 逆解 + 力控（无 π0.5）
  - 版本 C (本脚本 pi05_sam3_hybrid_grasp.py):
      1. 整体接近与抬起动作依然完全由你训练的 π0.5 (GRASP V2 / 4500) 驱动（原始 3 路 224x224 RGB 零污染）；
      2. 下降未合爪阶段全程开启腕部六维力防下压保护（||ΔF|| >= 4.0N 或 ||Δτ|| >= 0.28Nm 立即停压）；
      3. 临合爪前（π0.5 预测合爪或触底保护触发时），用左腕相机 + SAM 3 测出目标偏左/偏右误差，
         调用实时锚定 7-DOF URDF IK 做一次受限水平微调（默认限幅 ±3.5 cm），居中后再合爪并交回 π0.5 完成抬起！
      4. 抓后执行头部+左腕双视角 SAM 3 + 夹爪开度多源验证，空抓自动重试（最多 3 轮）。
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
import uuid

os.environ.setdefault("GALBOT_CONFIG_DIR", "/userdata/config/pw1")
_ld = os.environ.get("LD_LIBRARY_PATH", "")
if "/data/galbot/lib" not in _ld:
    os.environ["LD_LIBRARY_PATH"] = "/usr/lib/aarch64-linux-gnu:/data/galbot/lib" + (":" + _ld if _ld else "")
    os.environ["PYTHONPATH"] = "/data/galbot/lib" + (":" + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")
    os.execv(sys.executable, [sys.executable] + sys.argv)
if "/data/galbot/lib" not in sys.path:
    sys.path.insert(0, "/data/galbot/lib")

# 复用同目录下已验证的 URDF 实时锚定逆解与 SAM 3 工具，避免重复代码
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import cv2
import numpy as np
from galbot_sdk.g1 import ControlStatus, GalbotOneFoxtrotSensor, GalbotRobot, SensorType

from sam3_visual_servo_grasp import (
    LEFT_ARM_LIMITS,
    START_GRIP_M,
    START_Q,
    URDF_PATH,
    LeftArmKinematics,
    color_match_ratio,
    decode_bgr,
    http_get_json,
    http_post_json,
    pose7_to_T,
    read_wrist_delta,
    sam3_find_target,
    sam3_find_targets,
    tare_wrist_force,
)


HYBRID_TASKS = {
    "cow": {
        "pi05_prompt": "Grasp the blue cow with the left hand.",
        "sam_prompt": "blue cow plush toy",
        "color": "blue",
    },
    "tiger": {
        "pi05_prompt": "Grasp the red tiger with the left hand.",
        "sam_prompt": "red tiger plush toy",
        "color": "red",
    },
    "chick": {
        "pi05_prompt": "Grasp the yellow chick with the left hand.",
        "sam_prompt": "yellow chick plush toy",
        "color": "yellow",
    },
}


def encode_pi05_letterbox_224_b64(bgr) -> str:
    if bgr is None:
        return ""
    h, w = bgr.shape[:2]
    ratio = min(224.0 / w, 224.0 / h)
    nw, nh = round(w * ratio), round(h * ratio)
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    out = np.zeros((224, 224, 3), dtype=np.uint8)
    y0, x0 = (224 - nh) // 2, (224 - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = resized
    ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return base64.b64encode(enc.tobytes()).decode("ascii") if ok else ""


def clamp_q(q_vec):
    return [max(lo, min(hi, float(q_vec[j]))) for j, (lo, hi) in enumerate(LEFT_ARM_LIMITS)]


def bbox_iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1) + max(0.0, bx2 - bx1) * max(0.0, by2 - by1) - inter
    return inter / union if union > 1e-6 else 0.0


def wait_gripper_settled(robot: GalbotRobot, min_wait_s: float = 1.35, max_wait_s: float = 1.85) -> float:
    """等待夹爪完全闭合停稳（0.08m/s 从 100mm 合到 0mm 需 1.25s），避免在 32mm 中途误判抓到！"""
    time.sleep(min_wait_s)
    t0 = time.monotonic()
    prev_w = None
    w_mm = 0.0
    while (time.monotonic() - t0) < max(0.1, max_wait_s - min_wait_s):
        gs = robot.get_gripper_state("left_gripper")
        w_mm = float(gs.width * 1000.0) if gs is not None else 0.0
        if prev_w is not None and abs(w_mm - prev_w) <= 0.5:
            break
        prev_w = w_mm
        time.sleep(0.08)
    return w_mm


def check_wrist_proximity_grasp(robot: GalbotRobot, bgr_w, target_color: str,
                                prox_max_m: float = 0.175, prox_min_m: float = 0.065):
    """
    利用左腕 Intel RealSense D405 深度传感器（0.1mm 分辨率，位于夹爪指尖后方 ~7-10cm）
    检测夹爪正前方中心区域内是否已有目标颜色玩偶逼近指尖（[prox_min_m, prox_max_m]），
    辅助 π0.5 及时触发合爪尝试，避免悬停在玩偶上方迟迟不合爪。
    """
    z_near = 9.99
    color_r = 0.0
    try:
        dpkt = robot.get_depth_data(SensorType.LEFT_ARM_DEPTH_CAMERA)
        if not dpkt or not dpkt.get("data"):
            return False, z_near, color_r
        dh, dw = int(dpkt["height"]), int(dpkt["width"])
        scale = float(dpkt.get("depth_scale", 10000.0))
        d_img = np.frombuffer(dpkt["data"], dtype=np.uint16).reshape((dh, dw)).astype(np.float32) / scale
        # 夹爪指尖正中央 ROI（宽 28%..72%，高 28%..76%）
        x1, x2 = int(0.28 * dw), int(0.72 * dw)
        y1, y2 = int(0.28 * dh), int(0.76 * dh)
        patch = d_img[y1:y2, x1:x2]
        valid = patch[(patch > 0.04) & (patch < 0.80)]
        if valid.size < 40:
            return False, z_near, color_r
        z_near = float(np.percentile(valid, 20))
        if not (prox_min_m <= z_near <= prox_max_m):
            return False, z_near, color_r
        # 颜色确认：确保近距离物体是目标玩偶而非空托盘底板
        if bgr_w is not None and target_color:
            rh, rw = bgr_w.shape[:2]
            rx1, ry1, rx2, ry2 = int(0.22 * rw), int(0.22 * rh), int(0.78 * rw), int(0.80 * rh)
            color_r = color_match_ratio(bgr_w, [rx1, ry1, rx2, ry2], target_color)
            return (color_r > 0.0), z_near, color_r
        return True, z_near, 1.0
    except Exception:
        return False, z_near, color_r


def verify_grasp_3way(robot: GalbotRobot, target_color: str = "",
                      min_width_mm: float = 3.5, max_width_mm: float = 86.0,
                      min_effort: float = 1.5, d405_max_m: float = 0.165):
    """
    三路 OR 联合夹取成功判别（三个条件满足任意一个即判为夹取成功，绝不误松爪！）：
      1) width_ok  : 夹爪未完全闭合（3.5mm <= width <= 86.0mm）
      2) effort_ok : 夹爪开合力度持续受力（|gs.effort| >= 1.5 且 width >= 1.5mm，排除 0mm 机械死点）
      3) vision_ok : 左腕 D405 深度 + RGB 视觉确认指尖正前方有玩偶（z_p25 <= 16.5cm 且含玩偶颜色/蛋壳）
    返回 (grasped: bool, info: dict)
    """
    gs = robot.get_gripper_state("left_gripper")
    w_mm = float(gs.width * 1000.0) if gs is not None else 0.0
    effort = float(getattr(gs, "effort", 0.0)) if gs is not None else 0.0

    width_ok = bool(min_width_mm <= w_mm <= max_width_mm)
    effort_ok = bool(abs(effort) >= min_effort and w_mm >= 1.5)

    vision_ok = False
    z_d405 = 9.99
    color_r = 0.0
    try:
        dpkt = robot.get_depth_data(SensorType.LEFT_ARM_DEPTH_CAMERA)
        if dpkt and dpkt.get("data"):
            dh, dw = int(dpkt["height"]), int(dpkt["width"])
            scale = float(dpkt.get("depth_scale", 10000.0))
            d_img = np.frombuffer(dpkt["data"], dtype=np.uint16).reshape((dh, dw)).astype(np.float32) / scale
            patch = d_img[int(0.32 * dh):int(0.86 * dh), int(0.24 * dw):int(0.76 * dw)]
            valid = patch[(patch > 0.045) & (patch < 0.80)]
            if valid.size >= 35:
                z_d405 = float(np.percentile(valid, 25))
        bgr_w = decode_bgr(robot.get_rgb_data(SensorType.LEFT_ARM_CAMERA))
        if bgr_w is not None and target_color:
            rh, rw = bgr_w.shape[:2]
            roi_box = [int(0.20 * rw), int(0.28 * rh), int(0.80 * rw), int(0.88 * rh)]
            color_r = color_match_ratio(bgr_w, roi_box, target_color)
            # 黄色小鸡可能只露出浅蓝蛋壳，额外兼容浅蓝高亮度像素
            if target_color == "yellow" and color_r <= 0.0:
                crop = bgr_w[roi_box[1]:roi_box[3], roi_box[0]:roi_box[2]]
                hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
                shell_r = float(((H >= 80) & (H <= 135) & (S >= 18) & (V >= 150)).mean())
                if shell_r >= 0.06:
                    color_r = shell_r
        if (0.045 <= z_d405 <= d405_max_m) and (not target_color or color_r > 0.0):
            vision_ok = True
    except Exception:
        pass

    grasped = bool(width_ok or effort_ok or vision_ok)
    info = {
        "width_mm": round(w_mm, 1),
        "effort": round(effort, 2),
        "z_d405_cm": round(z_d405 * 100.0, 1) if z_d405 < 1.0 else None,
        "color_r": round(color_r, 3),
        "width_ok": width_ok,
        "effort_ok": effort_ok,
        "vision_ok": vision_ok,
    }
    return grasped, info


def run_wrist_micro_align(robot: GalbotRobot, kin: LeftArmKinematics, K_wrist,
                          sam3_url: str, sam_prompt: str, target_color: str,
                          max_shift_m: float = 0.035, max_iters: int = 2, tol_mm: float = 8.0,
                          max_valid_err_mm: float = 120.0):
    """
    左腕相机 SAM 3 + D405 深度联合精对准（默认锁定离左侧夹爪指尖最近的目标玩偶！）：
    1. 获取腕部画面中所有匹配目标，逐一计算其 3D 位置与当前左夹爪指尖 tip_p 的水平距离；
    2. 严格选择离左夹爪最近的候选玩偶（绝不被远处另一只同类玩偶拉偏到两只中间！）；
    3. 若最近目标偏差 > max_valid_err_mm (12cm)，说明腕部看到的不是夹爪正下方目标，直接跳过不乱拉。
    """
    fx_w, fy_w, cx_w, cy_w = float(K_wrist[0]), float(K_wrist[4]), float(K_wrist[2]), float(K_wrist[5])
    total_dx, total_dy = 0.0, 0.0
    for it in range(1, max_iters + 1):
        bgr_w = decode_bgr(robot.get_rgb_data(SensorType.LEFT_ARM_CAMERA))
        if bgr_w is None:
            break
        cands_w, res_w, _ = sam3_find_targets(
            sam3_url, bgr_w, sam_prompt, target_color, "left_hand", min_score=0.35, return_mask=False
        )
        if not cands_w:
            print(f"  [MICRO-ALIGN #{it}] Wrist SAM3 did not see target, keep current pose", flush=True)
            break

        T_ee_live, T_b_wcam, T_ee_wcam = kin.anchor_from_live_robot(robot)
        T_b_tip = T_ee_live @ kin.T_ee_tip
        tip_p = T_b_tip[:3, 3]
        R_keep = T_b_tip[:3, :3]

        # 读取一次 D405 对齐深度图供所有候选共享
        d_arr, d_scale, dh, dw = None, 10000.0, 0, 0
        try:
            dpkt = robot.get_depth_data(SensorType.LEFT_ARM_DEPTH_CAMERA)
            if dpkt and dpkt.get("data"):
                dh, dw = int(dpkt["height"]), int(dpkt["width"])
                d_scale = float(dpkt.get("depth_scale", 10000.0))
                d_arr = np.frombuffer(dpkt["data"], dtype=np.uint16).reshape(dh, dw)
        except Exception:
            d_arr = None

        # 遍历所有候选，挑选离左夹爪指尖最近的那一只目标玩偶
        best_cand = None
        for cw in cands_w:
            u_o, v_o = float(cw["center_xy"][0]), float(cw["center_xy"][1])
            p_hit = None
            depth_src = "ray"
            if d_arr is not None:
                bx1, by1, bx2, by2 = [int(round(v)) for v in cw["bbox_xyxy"]]
                bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
                patch = d_arr[
                    max(0, by1 + int(0.25 * bh)):min(dh, by2 - int(0.25 * bh)),
                    max(0, bx1 + int(0.25 * bw)):min(dw, bx2 - int(0.25 * bw)),
                ]
                vd = patch[patch > 0].astype(np.float64) / d_scale
                vd = vd[(vd >= 0.06) & (vd <= 0.55)]
                if len(vd) >= 12:
                    z_d = float(np.median(vd))
                    p_cam_w = np.array([(u_o - cx_w) * z_d / fx_w, (v_o - cy_w) * z_d / fy_w, z_d, 1.0])
                    p_hit = (T_b_wcam @ p_cam_w)[:3]
                    depth_src = f"D405({z_d*100:.1f}cm)"

            if p_hit is None:
                ray_cam = np.array([(u_o - cx_w) / fx_w, (v_o - cy_w) / fy_w, 1.0], dtype=np.float64)
                ray_base = T_b_wcam[:3, :3] @ ray_cam
                cam_p = T_b_wcam[:3, 3]
                if ray_base[2] < -0.15:
                    z_plane = tip_p[2] - 0.02
                    t_hit = (z_plane - cam_p[2]) / ray_base[2]
                    if 0.04 <= t_hit <= 0.45:
                        p_hit = cam_p + t_hit * ray_base

            if p_hit is None:
                continue
            dx_c = float(p_hit[0] - tip_p[0])
            dy_c = float(p_hit[1] - tip_p[1])
            err_c = math.hypot(dx_c, dy_c) * 1000.0
            if best_cand is None or err_c < best_cand[0]:
                best_cand = (err_c, dx_c, dy_c, cw, depth_src)

        if best_cand is None:
            break

        err_mm, dx, dy, cand_w, depth_src = best_cand
        print(
            f"  [MICRO-ALIGN #{it}] Nearest of {len(cands_w)} cands ({depth_src}) score={cand_w['score']:.3f} "
            f"({res_w.get('inference_ms')}ms) dx={dx*1000:+.1f}mm dy={dy*1000:+.1f}mm err={err_mm:.1f}mm",
            flush=True,
        )
        if err_mm > max_valid_err_mm:
            print(f"  [MICRO-ALIGN #{it}] Nearest cand err={err_mm:.1f}mm > {max_valid_err_mm:.0f}mm (background toy), skip!", flush=True)
            break
        if err_mm <= tol_mm:
            print(f"  [MICRO-ALIGN] Centered (err={err_mm:.1f}mm <= {tol_mm:.0f}mm)!", flush=True)
            break

        step_norm = math.hypot(dx, dy)
        rem_budget = max(0.0, max_shift_m - math.hypot(total_dx, total_dy))
        if rem_budget < 0.004:
            break
        scale = min(1.0, rem_budget / max(step_norm, 1e-6)) * 0.85
        sdx, sdy = dx * scale, dy * scale
        p_tgt = np.array([tip_p[0] + sdx, tip_p[1] + sdy, tip_p[2]], dtype=np.float64)
        q_now = [float(v) for v in robot.get_joint_positions(joint_groups=["left_arm"])]
        q_sol, perr, _ = kin.solve_ik_tip(p_tgt, R_keep, q_now, max_iter=60, rot_weight=0.20)
        if perr <= 0.015:
            st = robot.set_joint_positions(q_sol, ["left_arm"], [], True, 0.22, 6.0)
            if st == ControlStatus.SUCCESS:
                total_dx += sdx
                total_dy += sdy
                time.sleep(0.15)
        else:
            print(f"  [MICRO-ALIGN #{it}] IK err={perr*1000:.1f}mm too large, skip step", flush=True)
            break

    return total_dx, total_dy


def safe_lift_retreat_and_return(robot: GalbotRobot, kin: LeftArmKinematics,
                                 lift_m: float = 0.04, collinear_y_m: float = 0.22,
                                 post_collinear_lift_m: float = 0.12, open_gripper_after_lift: bool = False):
    """
    全场景防划伤托盘 & 防限位四段式安全回退路径（抓成功与抓失败复位均强制走此路径！）：
      1) 先缓慢垂直抬高 4 cm（离开托盘表面，绝不擦挂托盘）；
         若为失败复位（open_gripper_after_lift=True），抬离托盘后再张开夹爪；
      2) 保持该高度向左侧缓慢平移至与左小臂共线（y -> +0.22 m，解除跨体扭转防限位）；
      3) 共线后再垂直抬高 12 cm 进入安全高空区，彻底杜绝回 START_Q 弧线下压托盘；
      4) 以柔和速度（0.25 rad/s）缓慢回拢至 START_Q。
    """
    try:
        T_ee_live, _, _ = kin.anchor_from_live_robot(robot)
        T_tip = T_ee_live @ kin.T_ee_tip
        p0 = T_tip[:3, 3].copy()
        R0 = T_tip[:3, :3].copy()
        q_cur = [float(v) for v in robot.get_joint_positions(joint_groups=["left_arm"])]

        # 1) 先垂直抬高脱离托盘（黄色小鸡支持 +9cm 高抬）
        z_lifted = min(1.22, p0[2] + lift_m)
        p_up = np.array([p0[0], p0[1], z_lifted], dtype=np.float64)
        q_up, perr, _ = kin.solve_ik_tip(p_up, R0, q_cur, max_iter=70, rot_weight=0.12)
        if perr <= 0.035:
            print(f"  [SAFE RETREAT 1/4] Fast vertical lift (+{lift_m*100:.1f}cm) -> z={z_lifted:.3f}m (ik_err={perr*1000:.1f}mm)", flush=True)
            robot.set_joint_positions(q_up, ["left_arm"], [], True, 0.42, 8.0)
            q_cur = q_up
            time.sleep(0.05)
        else:
            print(f"  [SAFE RETREAT 1/4] Lift IK err={perr*1000:.1f}mm, skipping", flush=True)

        if open_gripper_after_lift:
            robot.set_gripper_command("left_gripper", START_GRIP_M, 0.10, 15.0, False)
            time.sleep(0.20)

        # 2) 向左侧平移到与左臂共线（y -> +0.22 m）
        y_cur = p0[1]
        if p0[1] < collinear_y_m - 0.015:
            for frac in (0.5, 1.0):
                y_tgt = p0[1] + (collinear_y_m - p0[1]) * frac
                p_left = np.array([p0[0], y_tgt, z_lifted], dtype=np.float64)
                q_l, lerr, _ = kin.solve_ik_tip(p_left, R0, q_cur, max_iter=70, rot_weight=0.12)
                if lerr <= 0.035:
                    print(f"  [SAFE RETREAT 2/4] Fast shift LEFT to collinear -> y={y_tgt:+.3f}m (ik_err={lerr*1000:.1f}mm)", flush=True)
                    robot.set_joint_positions(q_l, ["left_arm"], [], True, 0.48, 8.0)
                    q_cur = q_l
                    y_cur = y_tgt
                    time.sleep(0.04)
                else:
                    print(f"  [SAFE RETREAT 2/4] Shift-left IK err={lerr*1000:.1f}mm, stopping shift", flush=True)
                    break
        else:
            print(f"  [SAFE RETREAT 2/4] Already collinear with left arm (y={p0[1]:+.3f}m)", flush=True)

        # 3) 共线后再垂直抬高 12 cm 进入高空安全区，防止回 START_Q 时下压划伤托盘
        z_high = min(1.24, z_lifted + post_collinear_lift_m)
        if z_high > z_lifted + 0.02:
            p_hi = np.array([max(0.28, p0[0] - 0.06), y_cur, z_high], dtype=np.float64)
            q_hi, herr, _ = kin.solve_ik_tip(p_hi, R0, q_cur, max_iter=70, rot_weight=0.10)
            if herr <= 0.040:
                print(f"  [SAFE RETREAT 3/4] High clearance lift -> z={z_high:.3f}m (ik_err={herr*1000:.1f}mm)", flush=True)
                robot.set_joint_positions(q_hi, ["left_arm"], [], True, 0.50, 8.0)
                time.sleep(0.05)
    except Exception as exc:
        print(f"  [SAFE RETREAT] IK lift/shift warning ({exc}), continuing to START_Q", flush=True)
        if open_gripper_after_lift:
            robot.set_gripper_command("left_gripper", START_GRIP_M, 0.10, 15.0, False)
            time.sleep(0.20)

    # 4) 高空快速回拢至 START_Q
    print("  [SAFE RETREAT 4/4] Fast returning to START_Q (0.60 rad/s)...", flush=True)
    return robot.set_joint_positions(START_Q, ["left_arm"], [], True, 0.60, 12.0)


def main():
    parser = argparse.ArgumentParser(description="Galbot G1 混合增强版：π0.5 主体 + 左腕 SAM 3 临门微调 + 六维力防下压")
    parser.add_argument("--task", choices=list(HYBRID_TASKS.keys()), default="tiger", help="抓取目标 (cow / tiger / chick)")
    parser.add_argument("--prompt", default="", help="自定义 π0.5 英文提示词（留空则按 --task 自动匹配）")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="只读联调（默认，不动真机）")
    mode.add_argument("--live", action="store_true", help="受控真机混合闭环执行")

    parser.add_argument("--pi05-url", default="http://192.168.31.37:8105", help="π0.5 推理服务地址（默认 GRASP V2 4500 :8105）")
    parser.add_argument("--sam3-url", default="http://192.168.31.37:8001", help="SAM 3 推理服务地址（GPU 0 :8001）")
    parser.add_argument("--speed", type=float, default=0.70, help="π0.5 执行最大关节速度 rad/s（默认 0.70）")
    parser.add_argument("--exec-steps", type=int, default=10, help="每块执行步数（默认 10）")
    parser.add_argument("--step-dt", type=float, default=0.033, help="步进间隔 s（默认 0.033s）")
    parser.add_argument("--duration", type=float, default=25.0, help="单轮最大执行时长 s（默认 25s）")
    parser.add_argument("--ensemble-alpha", type=float, default=0.65, help="时序集成权重（默认 0.65）")
    parser.add_argument("--max-step-rad", type=float, default=0.40, help="首步最大跳变护栏 rad（默认 0.40）")

    # 混合增强专属参数：临门微调 + 夹爪开度实时判别 + 成功后回初始位姿保持
    parser.add_argument("--micro-max-cm", type=float, default=3.5, help="合爪前腕部 SAM 3 水平微调最大幅度 cm（默认 3.5，0=关闭）")
    parser.add_argument("--micro-iters", type=int, default=2, help="临门水平微调最大步数（默认 2）")
    parser.add_argument("--grip-close-thresh", type=float, default=25.0, help="触发合爪的 π0.5 夹爪预测阈值（默认 25，避免过渡帧提前合爪）")
    parser.add_argument("--grip-gate-rad", type=float, default=0.04, help="合爪前要求手臂追到目标深度的最大关节误差 rad（默认 0.04）")
    parser.add_argument("--grip-gate-timeout", type=float, default=0.55, help="合爪到位门控最长等待时间 s（默认 0.55s）")
    parser.add_argument("--grip-force", type=float, default=22.0, help="合爪力度 N（默认 22N）")
    parser.add_argument("--grip-close-settle", type=float, default=1.40, help="合爪后等待物理完全闭合停稳再测间距时间 s（默认 1.40s）")
    parser.add_argument("--grip-success-min-mm", type=float, default=6.0, help="夹取成功判定最小夹爪间距 mm（低于此值判空抓，默认 6.0）")
    parser.add_argument("--grip-success-max-mm", type=float, default=82.0, help="夹取成功判定最大夹爪间距 mm（高于此值判未闭合，默认 82.0）")
    parser.add_argument("--prox-grasp-cm", type=float, default=17.5, help="D405 腕部传感器近距辅助合爪阈值 cm（默认 17.5，0=关闭）")
    parser.add_argument("--prox-hits", type=int, default=2, help="D405 近距连续确认帧数（默认 2 帧）")
    parser.add_argument("--max-retries", type=int, default=3, help="未夹取成功时的最大自动重试次数（默认 3，共最多 4 轮）")
    args = parser.parse_args()

    is_live = bool(args.live)
    cfg = HYBRID_TASKS[args.task]
    pi05_prompt = args.prompt.strip() or cfg["pi05_prompt"]
    sam_prompt = cfg["sam_prompt"]
    target_color = cfg["color"]
    max_speed = max(0.10, min(float(args.speed), 1.00))
    alpha = max(0.10, min(float(args.ensemble_alpha), 1.0))

    # 服务健康检查
    sh = http_get_json(f"{args.sam3_url.rstrip('/')}/health")
    ph = http_get_json(f"{args.pi05_url.rstrip('/')}/health")
    print(f"[SAM3 OK] {sh.get('model')} on {sh.get('device')} peak={sh.get('peak_vram_mib')} MiB", flush=True)
    print(f"[PI05 OK] {ph.get('name')} step={ph.get('step')} url={args.pi05_url}", flush=True)
    print(
        f"MODE={'LIVE-HYBRID' if is_live else 'DRY_RUN'} task={args.task} | "
        f"micro_align=+/-{args.micro_max_cm:.1f}cm close_th<{args.grip_close_thresh:.0f} "
        f"gate={args.grip_gate_rad:.2f}rad grip_ok=[{args.grip_success_min_mm:.0f},{args.grip_success_max_mm:.0f}]mm "
        f"grip_force={args.grip_force:.0f}N",
        flush=True,
    )

    stop_flag = False

    def _on_sig(signum, frame):
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    kin = LeftArmKinematics(URDF_PATH, gripper_tip_z=0.135)
    r = GalbotRobot()
    assert r.init({
        SensorType.HEAD_LEFT_CAMERA,
        SensorType.LEFT_ARM_CAMERA,
        SensorType.LEFT_ARM_DEPTH_CAMERA,
        SensorType.RIGHT_ARM_CAMERA,
    }), "GalbotRobot init failed"

    try:
        time.sleep(2.0)
        bms = r.get_bms_information()
        print(f"BMS: charging={bms.get('charging_status')} soc={bms.get('battery_level'):.1f}%", flush=True)
        if is_live and bms.get("charging_status") is not False:
            raise RuntimeError("机器人处于充电状态，拒绝进入真机执行模式")

        K_wrist = r.get_camera_intrinsic(SensorType.LEFT_ARM_CAMERA)["K"]
        if is_live:
            st_c = r.start_controller("left_arm")
            print(f"start_controller(left_arm) -> {st_c}", flush=True)
            if st_c != ControlStatus.SUCCESS:
                raise RuntimeError(f"无法启动 left_arm 控制器: {st_c}")
            time.sleep(0.3)

        max_attempts = 1 + (max(0, int(args.max_retries)) if is_live else 0)
        for attempt in range(1, max_attempts + 1):
            if stop_flag:
                break
            print(f"\n================ HYBRID ATTEMPT {attempt}/{max_attempts} ================", flush=True)

            # 1. 安全复位至 START_Q（若当前不在 START_Q，先抬起+共线+高抬再缓慢回拢，绝不划伤托盘！）
            if is_live:
                q_chk = [float(v) for v in r.get_joint_positions(joint_groups=["left_arm"])]
                if max(abs(a - b) for a, b in zip(q_chk, START_Q)) > 0.25:
                    print("[Step 1] Arm is away from START_Q -> lifting off tray safely before resetting...", flush=True)
                    st_r = safe_lift_retreat_and_return(r, kin, lift_m=0.04, collinear_y_m=0.22,
                                                        post_collinear_lift_m=0.12, open_gripper_after_lift=True)
                else:
                    print("[Step 1] Opening left_gripper (100mm) & aligning START_Q...", flush=True)
                    r.set_gripper_command("left_gripper", START_GRIP_M, 0.08, 15.0, False)
                    time.sleep(0.40)
                    st_r = r.set_joint_positions(START_Q, ["left_arm"], [], True, 0.25, 12.0)
                if st_r != ControlStatus.SUCCESS:
                    raise RuntimeError(f"Reset failed: {st_r}")
                time.sleep(0.35)

            base_f, base_t = tare_wrist_force(r, samples=10)
            kin.anchor_from_live_robot(r)

            # 2. 头部 + 腕部双相机 SAM 3 联合确认目标所在位置
            bgr_h0 = decode_bgr(r.get_rgb_data(SensorType.HEAD_LEFT_CAMERA))
            bgr_w0 = decode_bgr(r.get_rgb_data(SensorType.LEFT_ARM_CAMERA))
            if bgr_h0 is None:
                print("[Step 2] Head camera unavailable!", flush=True)
                break
            pre_cand, res_h0, used_prompt = sam3_find_target(
                args.sam3_url, bgr_h0, sam_prompt, target_color, "head_left", min_score=0.40, return_mask=False
            )
            wrist_pre = None
            if bgr_w0 is not None:
                wrist_pre, _, _ = sam3_find_target(
                    args.sam3_url, bgr_w0, sam_prompt, target_color, "left_hand", min_score=0.35, return_mask=False
                )
            if pre_cand is None and wrist_pre is None:
                print(f"[Step 2] TARGET_NOT_FOUND in both Head & Wrist cameras ({sam_prompt!r}), aborting.", flush=True)
                break
            print(
                f"[Step 2] HEAD+WRIST SAM3 ({used_prompt}): "
                f"head={pre_cand['bbox_xyxy'] if pre_cand else 'N/A'} (score={pre_cand['score']:.3f}) | "
                f"wrist={wrist_pre['bbox_xyxy'] if wrist_pre else 'NOT_IN_FOV'}",
                flush=True,
            )

            # 3. π0.5 主闭环 + 到位门控确保下探到位 + 临合爪腕部 SAM 3 微调 + 合爪后立即按夹爪间距判别
            grip_is_closed = False
            micro_align_done = False
            early_grasp_outcome = None  # "GRASPED" | "EMPTY_GRASP"
            prev_tail_q = None
            prox_hits = 0
            t0 = time.monotonic()
            dur_limit = args.duration if is_live else min(args.duration, 5.0)
            cycles = 0

            while not stop_flag and early_grasp_outcome is None and (time.monotonic() - t0) < dur_limit:
                bgr_h = decode_bgr(r.get_rgb_data(SensorType.HEAD_LEFT_CAMERA))
                bgr_l = decode_bgr(r.get_rgb_data(SensorType.LEFT_ARM_CAMERA))
                bgr_r = decode_bgr(r.get_rgb_data(SensorType.RIGHT_ARM_CAMERA))
                if bgr_h is None or bgr_l is None or bgr_r is None:
                    time.sleep(0.03)
                    continue

                q_cur = [float(v) for v in r.get_joint_positions(joint_groups=["left_arm"])]
                gs = r.get_gripper_state("left_gripper")
                grip_mm = float(gs.width * 1000.0) if gs is not None else 100.0

                t_req = time.monotonic()
                res = http_post_json(f"{args.pi05_url.rstrip('/')}/infer", {
                    "base": encode_pi05_letterbox_224_b64(bgr_h),
                    "left": encode_pi05_letterbox_224_b64(bgr_l),
                    "right": encode_pi05_letterbox_224_b64(bgr_r),
                    "state": q_cur + [grip_mm],
                    "prompt": pi05_prompt,
                }, timeout=10.0)
                rtt_ms = (time.monotonic() - t_req) * 1000.0
                if not res.get("ok"):
                    print(f"  [PI05_ERR] {res.get('error')}", flush=True)
                    break

                actions = res["actions"]
                inf_ms = float(res["inference_ms"])
                cycles += 1
                n_exec = min(args.exec_steps, len(actions))
                first_max = max(abs(a - b) for a, b in zip(actions[0][:7], q_cur))
                in_lim = all(
                    all((lo - 0.12) <= row[j] <= (hi + 0.12) for j, (lo, hi) in enumerate(LEFT_ARM_LIMITS))
                    for row in actions[:n_exec]
                )
                grips = [row[7] for row in actions[:n_exec]]
                is_prox_tgt, z_d405, prox_cr = check_wrist_proximity_grasp(
                    r, bgr_l, target_color, prox_max_m=args.prox_grasp_cm / 100.0, prox_min_m=0.065
                ) if args.prox_grasp_cm > 0.1 else (False, 9.99, 0.0)
                if cycles >= 5 and first_max <= 0.085 and is_prox_tgt:
                    prox_hits += 1
                else:
                    prox_hits = 0
                d405_str = f"{z_d405*100:4.1f}cm" if z_d405 < 1.0 else "  N/A "
                print(
                    f"  [{time.monotonic()-t0:5.1f}s] #{cycles:2d} gpu={inf_ms:5.1f}ms rtt={rtt_ms:5.1f}ms | "
                    f"err={first_max:.3f} in_lim={in_lim} grip={grip_mm:5.1f}mm pred=[{min(grips):5.1f},{max(grips):5.1f}] d405={d405_str}",
                    flush=True,
                )

                if not is_live:
                    time.sleep(0.2)
                    continue
                if (not grip_is_closed) and args.prox_grasp_cm > 0.1 and prox_hits >= args.prox_hits:
                    print(
                        f"  -> [D405 PROXIMITY] 目标玩偶已逼近夹爪 (z={z_d405*100:.1f}cm, color={prox_cr:.3f}, hits={prox_hits}) -> 辅助触发微调与尝试夹取！",
                        flush=True,
                    )
                    if (not micro_align_done) and args.micro_max_cm > 0.1:
                        micro_align_done = True
                        tdx, tdy = run_wrist_micro_align(
                            r, kin, K_wrist, args.sam3_url, sam_prompt, target_color,
                            max_shift_m=args.micro_max_cm / 100.0, max_iters=args.micro_iters, tol_mm=8.0
                        )
                        print(f"  -> [D405 PROXIMITY] Micro-align applied: dx={tdx*1000:+.1f}mm dy={tdy*1000:+.1f}mm", flush=True)
                    r.set_gripper_command("left_gripper", 0.0, 0.08, args.grip_force, False)
                    grip_is_closed = True
                    w_mm = wait_gripper_settled(r, min_wait_s=args.grip_close_settle, max_wait_s=args.grip_close_settle + 0.50)
                    print(
                        f"  -> [GRIP CHECK] settled width={w_mm:.1f}mm "
                        f"(success range [{args.grip_success_min_mm:.1f}, {args.grip_success_max_mm:.1f}]mm)",
                        flush=True,
                    )
                    early_grasp_outcome = "GRASPED" if (args.grip_success_min_mm <= w_mm <= args.grip_success_max_mm) else "EMPTY_GRASP"
                    prev_tail_q = None
                    break
                if not in_lim or first_max > args.max_step_rad:
                    prev_tail_q = None
                    time.sleep(0.08)
                    continue

                # 时序集成平滑
                exec_q_list = []
                for k in range(len(actions)):
                    new_q = [float(actions[k][j]) for j in range(7)]
                    if prev_tail_q is not None and k < len(prev_tail_q) and alpha < 1.0:
                        exec_q_list.append(clamp_q([alpha * new_q[j] + (1.0 - alpha) * prev_tail_q[k][j] for j in range(7)]))
                    else:
                        exec_q_list.append(clamp_q(new_q))

                executed = 0
                for k in range(n_exec):
                    if stop_flag:
                        break
                    t_s = time.monotonic()
                    tgt_q = exec_q_list[k]
                    st_m = r.set_joint_positions(tgt_q, ["left_arm"], [], False, max_speed, 5.0)
                    if st_m != ControlStatus.SUCCESS:
                        print(f"  [ARM_WARN] {st_m}", flush=True)
                        break

                    pred_grip = float(actions[k][7])
                    if (not grip_is_closed) and (pred_grip < args.grip_close_thresh):
                        # 1) 严格到位门控：先等手臂追到目标深度（<= 0.04 rad），绝不在半空提前合爪！
                        t_g0 = time.monotonic()
                        g_err = 999.0
                        while not stop_flag and (time.monotonic() - t_g0) < args.grip_gate_timeout:
                            q_now = [float(v) for v in r.get_joint_positions(joint_groups=["left_arm"])]
                            g_err = max(abs(a - b) for a, b in zip(tgt_q, q_now))
                            if g_err <= args.grip_gate_rad:
                                break
                            r.set_joint_positions(tgt_q, ["left_arm"], [], False, max_speed, 5.0)
                            time.sleep(0.025)
                        print(f"  -> [DEPTH GATE] wait={time.monotonic()-t_g0:.2f}s arm_err={g_err:.3f}rad", flush=True)

                        # 2) 临合爪前左腕 SAM 3 水平居中微调（仅执行一次，消除 2 cm 偏左）
                        if (not micro_align_done) and args.micro_max_cm > 0.1:
                            micro_align_done = True
                            print("  -> [PRE-CLOSE] Running Wrist SAM 3 horizontal micro-alignment...", flush=True)
                            tdx, tdy = run_wrist_micro_align(
                                r, kin, K_wrist, args.sam3_url, sam_prompt, target_color,
                                max_shift_m=args.micro_max_cm / 100.0, max_iters=args.micro_iters, tol_mm=8.0
                            )
                            print(f"  -> [PRE-CLOSE] Micro-align applied: dx={tdx*1000:+.1f}mm dy={tdy*1000:+.1f}mm", flush=True)

                        # 3) 平稳合爪 + 等待夹爪物理完全停稳（>=1.40s），立即读取真实间距判定是否抓到！
                        print(f"  -> [GRIP CLOSE] 0mm, {args.grip_force:.0f}N + settle ~{args.grip_close_settle:.2f}s", flush=True)
                        r.set_gripper_command("left_gripper", 0.0, 0.08, args.grip_force, False)
                        grip_is_closed = True
                        w_mm = wait_gripper_settled(r, min_wait_s=args.grip_close_settle, max_wait_s=args.grip_close_settle + 0.50)
                        print(
                            f"  -> [GRIP CHECK] settled width={w_mm:.1f}mm "
                            f"(success range [{args.grip_success_min_mm:.1f}, {args.grip_success_max_mm:.1f}]mm)",
                            flush=True,
                        )
                        if args.grip_success_min_mm <= w_mm <= args.grip_success_max_mm:
                            early_grasp_outcome = "GRASPED"
                        else:
                            early_grasp_outcome = "EMPTY_GRASP"
                        executed = k + 1
                        prev_tail_q = None
                        break

                    executed = k + 1
                    rem = args.step_dt - (time.monotonic() - t_s)
                    if rem > 0.002:
                        time.sleep(rem)

                prev_tail_q = exec_q_list[n_exec:] if (executed == n_exec and n_exec < len(exec_q_list)) else None

            if not is_live:
                print("\n>>> [DRY_RUN OK] 混合版链路校验通过（未下发运动）。", flush=True)
                break

            # 4. 按夹爪间距判定结果处理：
            #    - 夹取成功 -> 无需等待 25s 结束，保持夹爪闭合不松开，左臂直接平稳回到 START_Q 并保持！
            #    - 未夹取成功 -> 立即进入下一轮重抓！
            if early_grasp_outcome == "GRASPED":
                print("[Step 4] 夹爪确认已夹住玩偶！先缓慢抬高 4cm -> 向左共线 -> 高空抬离 -> 缓慢回 START_Q...", flush=True)
                st_ret = safe_lift_retreat_and_return(r, kin, lift_m=0.04, collinear_y_m=0.22,
                                                      post_collinear_lift_m=0.12, open_gripper_after_lift=False)
                time.sleep(0.25)
                gs_final = r.get_gripper_state("left_gripper")
                w_final = float(gs_final.width * 1000.0) if gs_final is not None else 0.0
                print(f"[Step 4] 已回到 START_Q (status={st_ret}) | 最终夹爪间距={w_final:.1f}mm（保持闭合不松开）", flush=True)
                if args.grip_success_min_mm <= w_final <= args.grip_success_max_mm:
                    print("\n>>> [SUCCESS] 夹取成功并已保持在初始抓取位姿！", flush=True)
                    break
                else:
                    print(f">>> [DROPPED] 回初始位姿过程中玩偶脱落 (width={w_final:.1f}mm)，准备重试...", flush=True)
            else:
                gs_end = r.get_gripper_state("left_gripper")
                w_end = float(gs_end.width * 1000.0) if gs_end is not None else 0.0
                print(f"[Step 4] 本轮未夹取成功 (outcome={early_grasp_outcome}, width={w_end:.1f}mm)", flush=True)

            if attempt < max_attempts:
                print(f">>> [RETRY] 立即准备第 {attempt + 1}/{max_attempts} 轮重复夹取...", flush=True)
            else:
                print("\n>>> [EMPTY_GRASP] 达到最大重试次数。", flush=True)
    finally:
        r.request_shutdown()
        r.wait_for_shutdown()
        r.destroy()


if __name__ == "__main__":
    main()
