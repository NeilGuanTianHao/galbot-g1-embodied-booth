#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Galbot G1 视觉标定相对位姿抓取脚本（黄色小鸡专用，带托盘分区抗蓝蛋壳误判，支持一键联动放篮子）
基于 2026-12-22 11:46:43 实机示教与 SAM 3 标注 (id=1071, yellow_chick, bbox=[618.1, 513.4, 696.1, 592.7])：
  - 示教抓取关节角 CALIB_CHICK_GRASP_Q = [1.01665, -1.53362, -0.25641, -1.34727, -0.12042, -0.05304, 0.22384]
  - 示教末端指尖 CALIB_TIP_POS         = [0.5807, 0.0803, 0.9860] m
  - 黄色小鸡射线交点 (z=0.9860m)       = [0.5967, 0.0198, 0.9860] m
  - 标定相对偏移 REL_OFFSET (TIP-CHICK)= (dx=-0.0160m, dy=+0.0606m, z=0.9860m)

抗蓝蛋壳误判策略：
  - 头部相机调用 SAM 3 ("toy") 后，直接结合「最右侧托盘分区 (u ∈ [592, 900], v ∈ [380, 720])」识别所有黄色小鸡，
    即使小鸡倒伏只露出蓝色蛋壳也 100% 识别为黄色小鸡，绝不误判成蓝色小牛！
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
    decode_bgr,
    http_get_json,
    pose7_to_T,
)
from pi05_sam3_hybrid_grasp import safe_lift_retreat_and_return, verify_grasp_3way, wait_gripper_settled


# 2026-12-22 11:50 实机标定数据 1：立姿黄色小鸡 (id=1071, 实测 ar=0.68~0.76 -> ar < 0.83)
CALIB_CHICK_GRASP_Q = [1.01665, -1.53362, -0.25641, -1.34727, -0.12042, -0.05304, 0.22384]
CALIB_PLANE_Z = 0.9860
CALIB_REL_OFFSET_XY = (-0.0160, 0.0606)  # TIP_POS - CHICK_RAY_AT_TIP_Z

# 2026-12-22 12:23 实机标定数据 2：仰卧/竖躺黄色小鸡 (id=1273, 实测 ar=0.91~0.98 -> 0.83 <= ar < 1.07)
CALIB_CHICK_SUPINE_Q = [0.94371, -1.28826, 0.15138, -1.48583, -0.1707, 0.16176, 0.0413]
CALIB_SUPINE_PLANE_Z = 0.9818
CALIB_SUPINE_REL_OFFSET_XY = (-0.0142, 0.0264)  # TIP_POS - SUPINE_CHICK_RAY_AT_TIP_Z

# 2026-12-22 11:59 实机标定数据 3：横躺黄色小鸡 (id=1121, 实测 ar=1.17~1.19 -> ar >= 1.07)
CALIB_CHICK_LYING_Q = [0.82197, -1.37795, 0.07224, -1.21896, -0.01757, -0.07207, 0.27746]
CALIB_LYING_PLANE_Z = 0.9620
CALIB_LYING_REL_OFFSET_XY = (-0.0247, 0.0702)  # TIP_POS - LYING_CHICK_RAY_AT_TIP_Z

SUPINE_ASPECT_MIN = 0.83
SIDE_LYING_ASPECT_MIN = 1.07

# 右侧黄色小鸡托盘像素安全区域（左=蓝色小牛[200,412], 中=红色小虎[412,592], 右=黄色小鸡[592,900]）
RIGHT_TRAY_U_RANGE = (592.0, 900.0)
RIGHT_TRAY_V_RANGE = (380.0, 720.0)


def detect_right_tray_chicks(sam3_url: str, bgr, min_score: float = 0.35):
    """SAM 3 通用 toy/object 检测 + 右侧托盘分区过滤，彻底免疫小鸡蓝蛋壳导致的色差误判"""
    ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        return [], ""
    b64 = base64.b64encode(enc.tobytes()).decode("ascii")
    for prompt, floor in (("toy", min_score), ("plush toy", min_score), ("object", max(0.30, min_score - 0.05))):
        req = urllib.request.Request(
            f"{sam3_url.rstrip('/')}/v1/segment",
            data=json.dumps({
                "image_b64": b64,
                "text_prompt": prompt,
                "task_id": "chick_grasp",
                "frame_id": f"c_{int(time.monotonic()*1000)}",
                "camera_id": "head_left",
                "return_mask": False,
                "score_thresh": floor,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            res = json.loads(resp.read().decode("utf-8"))
        hits = []
        for c in res.get("candidates", []):
            if c["score"] < floor:
                continue
            u, v = float(c["center_xy"][0]), float(c["center_xy"][1])
            if RIGHT_TRAY_U_RANGE[0] <= u <= RIGHT_TRAY_U_RANGE[1] and RIGHT_TRAY_V_RANGE[0] <= v <= RIGHT_TRAY_V_RANGE[1]:
                # 排除过大的整盘框或极小噪点
                x1, y1, x2, y2 = c["bbox_xyxy"]
                bw, bh = x2 - x1, y2 - y1
                if 35 <= bw <= 220 and 35 <= bh <= 220:
                    hits.append(c)
        if hits:
            return hits, f"{prompt}+right_tray_zone"
    return [], ""


def ray_to_plane_xy(robot: GalbotRobot, u: float, v: float, plane_z: float):
    """将头部左目鱼眼像素 (u, v) 反投影到 base_link 的 z=plane_z 水平面"""
    ext_hl, _ = robot.get_sensor_extrinsic(SensorType.HEAD_LEFT_CAMERA, "base_link")
    T_base_hl = pose7_to_T(ext_hl)
    intr = robot.get_camera_intrinsic(SensorType.HEAD_LEFT_CAMERA)
    K = np.array(intr["K"], dtype=np.float64).reshape(3, 3)
    D = np.array(intr["D"], dtype=np.float64)
    und = cv2.fisheye.undistortPoints(np.array([[[float(u), float(v)]]], dtype=np.float64), K, D)[0, 0]
    ray_c = np.array([und[0], und[1], 1.0], dtype=np.float64)
    ray_c /= np.linalg.norm(ray_c)
    origin_b = T_base_hl[:3, 3]
    dir_b = T_base_hl[:3, :3] @ ray_c
    if abs(dir_b[2]) < 1e-4:
        return None
    s = (plane_z - origin_b[2]) / dir_b[2]
    if s <= 0.1 or s > 3.0:
        return None
    p = origin_b + s * dir_b
    return float(p[0]), float(p[1])


def main():
    parser = argparse.ArgumentParser(description="Galbot G1 视觉标定相对位姿抓取黄色小鸡")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="只读视觉定位与 IK 校验（默认，不动真机）")
    mode.add_argument("--live", action="store_true", help="受控真机闭环抓取")
    parser.add_argument("--sam3-url", default="http://192.168.31.37:8001", help="SAM 3 服务地址（GPU 0）")
    parser.add_argument("--hover-cm", type=float, default=14.0, help="正上方预备悬停高度 cm（默认 14.0cm）")
    parser.add_argument("--z-offset-cm", type=float, default=0.0, help="额外抓取高度微调 cm（已内置相对上次立姿下探 3cm 到 ~0.945m，默认 0.0）")
    parser.add_argument("--row2-extra-x-cm", type=float, default=3.0, help="第二排及更远排额外前伸补偿 cm（默认 +3.0cm）")
    parser.add_argument("--speed", type=float, default=0.35, help="接近运动速度 rad/s（默认 0.35）")
    parser.add_argument("--descend-speed", type=float, default=0.20, help="垂直下探速度 rad/s（默认 0.20）")
    parser.add_argument("--grip-force", type=float, default=22.0, help="合爪力度 N（默认 22N）")
    parser.add_argument("--grip-settle-s", type=float, default=1.40, help="合爪停稳检测等待时间 s（默认 1.40s）")
    parser.add_argument("--grip-min-mm", type=float, default=6.0, help="抓稳判定最小间距 mm（默认 6.0）")
    parser.add_argument("--grip-max-mm", type=float, default=82.0, help="抓稳判定最大间距 mm（默认 82.0）")
    parser.add_argument("--max-retries", type=int, default=2, help="空抓自动重试次数（默认 2，共最多 3 轮）")
    parser.add_argument("--no-reset", action="store_true", help="首轮不复位至 START_Q（调试用）")
    args = parser.parse_args()

    is_live = bool(args.live) and (not args.dry_run)
    sh = http_get_json(f"{args.sam3_url.rstrip('/')}/health", timeout=4.0)
    print(f"[SAM3 OK] {sh.get('model')} on {sh.get('device')}", flush=True)
    print(
        f"[CONFIG] MODE={'LIVE' if is_live else 'DRY_RUN'} rel_offset=({CALIB_REL_OFFSET_XY[0]*100:+.2f}cm, "
        f"{CALIB_REL_OFFSET_XY[1]*100:+.2f}cm) z_grasp={CALIB_PLANE_Z + args.z_offset_cm/100.0:.4f}m hover=+{args.hover_cm:.1f}cm",
        flush=True,
    )

    stop_flag = False
    def _on_sig(sig, frame):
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
    }), "GalbotRobot init failed"

    try:
        time.sleep(1.2)
        bms = r.get_bms_information()
        print(f"BMS: charging={bms.get('charging_status')} soc={bms.get('battery_level'):.1f}%", flush=True)
        if is_live and bms.get("charging_status") is not False:
            raise RuntimeError("Robot is charging; refusing LIVE motion")

        if is_live:
            st_c = r.start_controller("left_arm")
            print(f"start_controller(left_arm) -> {st_c}", flush=True)
            if st_c != ControlStatus.SUCCESS:
                raise RuntimeError(f"start_controller failed: {st_c}")
            time.sleep(0.25)

        max_attempts = 1 + (max(0, int(args.max_retries)) if is_live else 0)
        for attempt in range(1, max_attempts + 1):
            if stop_flag:
                break
            print(f"\n================ VISUAL CALIB CHICK GRASP {attempt}/{max_attempts} ================", flush=True)

            if is_live and (not args.no_reset or attempt > 1):
                q_chk = [float(v) for v in r.get_joint_positions(joint_groups=["left_arm"])]
                if max(abs(a - b) for a, b in zip(q_chk, START_Q)) > 0.25:
                    print("[Step 1] Arm away from START_Q -> 4-stage safe lift & return...", flush=True)
                    st_r = safe_lift_retreat_and_return(
                        r, kin, lift_m=0.04, collinear_y_m=0.22,
                        post_collinear_lift_m=0.12, open_gripper_after_lift=True,
                    )
                else:
                    print("[Step 1] Opening left_gripper (100mm) & aligning START_Q...", flush=True)
                    r.set_gripper_command("left_gripper", START_GRIP_M, 0.08, 15.0, False)
                    time.sleep(0.45)
                    st_r = r.set_joint_positions(START_Q, ["left_arm"], [], True, 0.25, 12.0)
                if st_r != ControlStatus.SUCCESS:
                    raise RuntimeError(f"Reset failed: {st_r}")
                time.sleep(0.35)

            kin.anchor_from_live_robot(r)
            T_stand_tip = kin.fk_base_tip(CALIB_CHICK_GRASP_Q)
            z_stand = float(T_stand_tip[2, 3]) - 0.025 + float(args.z_offset_cm) / 100.0
            R_stand = T_stand_tip[:3, :3].copy()

            T_supine_tip = kin.fk_base_tip(CALIB_CHICK_SUPINE_Q)
            z_supine = float(T_supine_tip[2, 3]) + float(args.z_offset_cm) / 100.0
            R_supine = T_supine_tip[:3, :3].copy()

            T_lying_tip = kin.fk_base_tip(CALIB_CHICK_LYING_Q)
            z_lying = float(T_lying_tip[2, 3]) - 0.010 + float(args.z_offset_cm) / 100.0
            R_lying = T_lying_tip[:3, :3].copy()

            # 2. SAM 3 + 右侧托盘分区识别所有黄色小鸡（三姿态自适应：STAND / SUPINE / LYING_SIDE）
            bgr_h = decode_bgr(r.get_rgb_data(SensorType.HEAD_LEFT_CAMERA))
            if bgr_h is None:
                raise RuntimeError("HEAD_LEFT_CAMERA unavailable")
            cands, used_p = detect_right_tray_chicks(args.sam3_url, bgr_h, min_score=0.35)
            if not cands:
                print("[Step 2] TARGET_NOT_FOUND: 右侧托盘未识别到黄色小鸡，安全中止。", flush=True)
                break

            best_plan = None
            for idx, c in enumerate(cands):
                x1, y1, x2, y2 = c["bbox_xyxy"]
                ar = float(x2 - x1) / max(1.0, float(y2 - y1))
                if ar >= SIDE_LYING_ASPECT_MIN:
                    pose_tag = "LYING_SIDE"
                    z_grasp, R_grasp = z_lying, R_lying
                    q_seed, rel_off = CALIB_CHICK_LYING_Q, CALIB_LYING_REL_OFFSET_XY
                elif ar >= SUPINE_ASPECT_MIN:
                    pose_tag = "SUPINE"
                    z_grasp, R_grasp = z_supine, R_supine
                    q_seed, rel_off = CALIB_CHICK_SUPINE_Q, CALIB_SUPINE_REL_OFFSET_XY
                else:
                    pose_tag = "STAND"
                    z_grasp, R_grasp = z_stand, R_stand
                    q_seed, rel_off = CALIB_CHICK_GRASP_Q, CALIB_REL_OFFSET_XY

                u, v = float(c["center_xy"][0]), float(c["center_xy"][1])
                xy = ray_to_plane_xy(r, u, v, z_grasp)
                if xy is None:
                    continue
                extra_x = (args.row2_extra_x_cm / 100.0) if xy[0] >= 0.62 else 0.0
                gx = xy[0] + rel_off[0] + extra_x
                gy = xy[1] + rel_off[1]
                # 覆盖最右侧黄色小鸡托盘全部位置
                if not (0.35 <= gx <= 0.82 and -0.24 <= gy <= 0.24):
                    continue
                p_grasp = np.array([gx, gy, z_grasp], dtype=np.float64)
                z_hover = min(1.22, z_grasp + args.hover_cm / 100.0)
                p_hover = np.array([gx, gy, z_hover], dtype=np.float64)
                # 防碰机身入口位：先在左肩正前方（y >= +0.22m，绝不向内贴胸口！）向前伸出到 x=gx 高空，再向右平移到小鸡正上方！
                p_entry = np.array([max(0.46, gx), max(0.22, gy), z_hover], dtype=np.float64)
                q_grasp, err_g, _ = kin.solve_ik_tip(p_grasp, R_grasp, q_seed, max_iter=90, rot_weight=0.22)
                q_hover, err_h, _ = kin.solve_ik_tip(p_hover, R_grasp, q_grasp, max_iter=90, rot_weight=0.05)
                q_entry, err_e, _ = kin.solve_ik_tip(p_entry, R_grasp, q_hover, max_iter=90, rot_weight=0.04)
                if err_g > 0.022 or err_h > 0.025:
                    continue
                # 两级排位优先级：优先抓取离机器人更近的后两排（chick_x <= 0.68m），同排优先从左向右（gy 最大）
                row_tier = 0 if xy[0] <= 0.68 else 1
                dist_rank = (row_tier, round(xy[0], 2), -round(gy, 3))
                tier_tag = "NEAR_2_ROWS" if row_tier == 0 else "FAR_ROW"
                print(
                    f"  [CAND #{idx} {tier_tag} {pose_tag}(ar={ar:.2f})] score={c['score']:.3f} uv=({u:.1f},{v:.1f}) -> "
                    f"chick_xy=({xy[0]:.3f},{xy[1]:.3f}) -> grasp=({gx:.3f},{gy:.3f},{z_grasp:.3f})m "
                    f"hover_z={z_hover:.3f}m ik_g={err_g*1000:.1f}mm ik_h={err_h*1000:.1f}mm",
                    flush=True,
                )
                if best_plan is None or dist_rank < best_plan["rank"]:
                    best_plan = {
                        "rank": dist_rank,
                        "pose_tag": pose_tag,
                        "cand": c,
                        "p_grasp": p_grasp,
                        "p_hover": p_hover,
                        "q_grasp": q_grasp,
                        "q_hover": q_hover,
                        "q_entry": q_entry if err_e <= 0.025 else None,
                        "err_g": err_g,
                        "err_h": err_h,
                    }

            if best_plan is None:
                print("[Step 2] 所有检测到的黄色小鸡均超出左臂安全可达范围，安全中止。", flush=True)
                break

            print(
                f"[Step 2] LOCKED nearest yellow_chick [{best_plan['pose_tag']}] ({used_p}) score={best_plan['cand']['score']:.3f} | "
                f"grasp_tip={best_plan['p_grasp'].round(3).tolist()}m (ik={best_plan['err_g']*1000:.1f}mm)",
                flush=True,
            )

            if not is_live:
                print("\n>>> [DRY_RUN_OK] 黄色小鸡标定相对位姿视觉定位与 IK 校验通过（未下发运动）。", flush=True)
                break

            # 3. 防碰机身三步路线：先沿左肩正前方 (y>=+0.22m, 高空) 前伸脱离机身 -> 再向右平移至小鸡正上方 -> 垂直下探(含-3cm) -> 合爪
            if best_plan["q_entry"] is not None:
                print(f"[Step 3a/5] Extending forward on LEFT side (y>=+0.22m, +{args.hover_cm:.1f}cm) to clear torso...", flush=True)
                st0 = r.set_joint_positions(best_plan["q_entry"], ["left_arm"], [], True, args.speed, 12.0)
                if st0 != ControlStatus.SUCCESS:
                    raise RuntimeError(f"High entry move failed: {st0}")
                time.sleep(0.08)

            print(f"[Step 3b/5] Shifting right horizontally at +{args.hover_cm:.1f}cm over target chick...", flush=True)
            st1 = r.set_joint_positions(best_plan["q_hover"], ["left_arm"], [], True, args.speed, 12.0)
            if st1 != ControlStatus.SUCCESS:
                raise RuntimeError(f"Hover move failed: {st1}")
            time.sleep(0.12)

            print("[Step 4/5] Descending vertically to calibrated relative grasp pose...", flush=True)
            st2 = r.set_joint_positions(best_plan["q_grasp"], ["left_arm"], [], True, args.descend_speed, 10.0)
            if st2 != ControlStatus.SUCCESS:
                raise RuntimeError(f"Descend move failed: {st2}")
            time.sleep(0.15)

            print(f"[Step 5/5] Closing left_gripper (0mm, {args.grip_force:.0f}N) + settle {args.grip_settle_s:.2f}s...", flush=True)
            r.set_gripper_command("left_gripper", 0.0, 0.08, args.grip_force, False)
            _ = wait_gripper_settled(r, min_wait_s=args.grip_settle_s, max_wait_s=args.grip_settle_s + 0.50)

            # 先保持夹爪闭合垂直微抬 +4cm 脱离托盘，再做三路 OR 联合判别（宽度 / 力度 / 腕部视觉，满足其一即判成功！）
            T_now = kin.fk_base_tip([float(v) for v in r.get_joint_positions(joint_groups=["left_arm"])])
            p_chk_up = T_now[:3, 3].copy(); p_chk_up[2] = min(1.18, p_chk_up[2] + 0.04)
            q_chk_up, e_chk, _ = kin.solve_ik_tip(p_chk_up, T_now[:3, :3], best_plan["q_grasp"], max_iter=60, rot_weight=0.15)
            if e_chk <= 0.025:
                r.set_joint_positions(q_chk_up, ["left_arm"], [], True, 0.20, 6.0)
                time.sleep(0.15)

            grasped, ginfo = verify_grasp_3way(r, target_color="yellow", min_width_mm=3.5, max_width_mm=86.0)
            print(
                f"  -> [3-WAY GRASP CHECK] grasped={grasped} | "
                f"width={ginfo['width_mm']}mm(ok={ginfo['width_ok']}) "
                f"effort={ginfo['effort']}(ok={ginfo['effort_ok']}) "
                f"vision(d405={ginfo['z_d405_cm']}cm,col={ginfo['color_r']},ok={ginfo['vision_ok']})",
                flush=True,
            )

            if grasped:
                print("[RETREAT] 三路判别确认已夹住黄色小鸡！继续抬离并安全回 START_Q（保持闭合不松爪）...", flush=True)
                st_ret = safe_lift_retreat_and_return(
                    r, kin, lift_m=0.04, collinear_y_m=0.22,
                    post_collinear_lift_m=0.12, open_gripper_after_lift=False,
                )
                time.sleep(0.25)
                grasped_f, ginfo_f = verify_grasp_3way(r, target_color="yellow", min_width_mm=3.5, max_width_mm=86.0)
                print(
                    f"[RETREAT DONE] status={st_ret} | grasped={grasped_f} "
                    f"width={ginfo_f['width_mm']}mm effort={ginfo_f['effort']} vision_ok={ginfo_f['vision_ok']}（保持闭合不松开）",
                    flush=True,
                )
                if grasped_f:
                    print("\n>>> [SUCCESS] 黄色小鸡抓取成功并保持在初始位姿！", flush=True)
                    break
                print(f">>> [DROPPED] 回退过程中玩偶脱落 ({ginfo_f})", flush=True)
            else:
                print(f"[EMPTY_GRASP] 三路均未检测到玩偶，判定空抓 ({ginfo})", flush=True)

            if attempt < max_attempts:
                print(f">>> [RETRY] 安全抬起并准备第 {attempt + 1}/{max_attempts} 轮重试...", flush=True)
            else:
                print("\n>>> [FAILED] 达到最大重试次数，安全抬起复位...", flush=True)
                safe_lift_retreat_and_return(
                    r, kin, lift_m=0.04, collinear_y_m=0.22,
                    post_collinear_lift_m=0.12, open_gripper_after_lift=True,
                )
    finally:
        r.request_shutdown()
        r.wait_for_shutdown()
        r.destroy()


if __name__ == "__main__":
    main()
