#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Galbot G1 视觉标定相对位姿抓取脚本（蓝色小牛专用，支持后续一键联动放置进篮子）
基于 2026-12-22 11:06:37 实机示教与 SAM 3 标注 (id=150, blue_cow 71%, bbox=[337.6, 585.0, 406.3, 648.5])：
  - 示教抓取关节角 CALIB_COW_GRASP_Q = [1.32378, -1.52422, -0.87688, -1.57504, -0.12368, 0.08643, 0.03109]
  - 示教末端指尖 CALIB_TIP_POS       = [0.4831, 0.3907, 0.9603] m
  - 示教末端姿态 CALIB_TIP_R         = 实测精确旋转矩阵（保持夹爪与小牛示教夹角）
  - 蓝色小牛射线交点 (z=0.9603m)     = [0.5069, 0.3399, 0.9603] m
  - 标定相对偏移 REL_OFFSET (TIP-COW)= (dx=-0.0238m, dy=+0.0508m, z=0.9603m)

执行流程：
  1. 安全复位至 START_Q 并张开夹爪 (100mm)
  2. 头部相机 SAM 3 姿态无关识别蓝色小牛（四级兜底，默认选离左夹爪最近的可达蓝色小牛）
  3. 计算目标小牛在标定平面上的位置 + 施加精确示教相对偏移 (-2.38cm, +5.08cm, z=0.9603m)
  4. 高空悬停 (+9cm) -> 垂直平稳下探至精确相对抓取位姿 -> 22N 合爪 + 1.40s 停稳判别间距 (6~82mm)
  5. 抓稳后走四段防划托盘安全抬起并保持闭合回 START_Q；空抓自动安全抬起重试（最多 3 轮）
"""

import argparse
import math
import os
import signal
import sys
import time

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
    sam3_find_targets,
)
from pi05_sam3_hybrid_grasp import safe_lift_retreat_and_return, verify_grasp_3way, wait_gripper_settled


# 2026-12-22 11:09 实机标定数据（右下角蓝色小牛 id=150）
CALIB_COW_GRASP_Q = [1.32378, -1.52422, -0.87688, -1.57504, -0.12368, 0.08643, 0.03109]
CALIB_PLANE_Z = 0.9603
CALIB_REL_OFFSET_XY = (-0.0238, 0.0508)  # TIP_POS - COW_RAY_AT_TIP_Z
CALIB_TIP_R = np.array([
    [0.89706, -0.30721, 0.31767],
    [0.29673,  0.95142, 0.08217],
    [-0.32748, 0.02055, 0.94463],
], dtype=np.float64)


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
    parser = argparse.ArgumentParser(description="Galbot G1 视觉标定相对位姿抓取蓝色小牛")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="只读视觉定位与 IK 校验（默认，不动真机）")
    mode.add_argument("--live", action="store_true", help="受控真机闭环抓取")
    parser.add_argument("--sam3-url", default="http://192.168.31.37:8001", help="SAM 3 服务地址（GPU 0）")
    parser.add_argument("--hover-cm", type=float, default=14.0, help="正上方预备悬停高度 cm（在原 9cm 基础上提升 5cm -> 默认 14.0cm）")
    parser.add_argument("--z-offset-cm", type=float, default=0.0, help="抓取高度微调 cm（+抬高/-压低，默认 0.0）")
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
            print(f"\n================ VISUAL CALIB COW GRASP {attempt}/{max_attempts} ================", flush=True)

            # 1. 安全复位到 START_Q，确保头部相机视野完全无遮挡！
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
            # 动态按实时标定的示教末端高度计算平面 z（消除机身微差）
            T_cal_tip = kin.fk_base_tip(CALIB_COW_GRASP_Q)
            z_grasp = float(T_cal_tip[2, 3]) + float(args.z_offset_cm) / 100.0
            R_grasp = T_cal_tip[:3, :3].copy()

            # 2. 头部相机 SAM 3 识别所有蓝色小牛，选出左臂可达且离左夹爪最近的一只
            bgr_h = decode_bgr(r.get_rgb_data(SensorType.HEAD_LEFT_CAMERA))
            if bgr_h is None:
                raise RuntimeError("HEAD_LEFT_CAMERA unavailable")
            cands, res_h, used_p = sam3_find_targets(
                args.sam3_url, bgr_h, "blue cow plush toy", "blue", "head_left", min_score=0.40, return_mask=False
            )
            if not cands:
                print("[Step 2] TARGET_NOT_FOUND: 视野内未识别到蓝色小牛，安全中止。", flush=True)
                break

            # 计算每只蓝色小牛对应的目标抓取位姿并校验可达性，优先选离机器人左前最近（x 最小、贴近左臂 y≈0.35m）
            best_plan = None
            for idx, c in enumerate(cands):
                u, v = float(c["center_xy"][0]), float(c["center_xy"][1])
                xy = ray_to_plane_xy(r, u, v, z_grasp)
                if xy is None:
                    continue
                extra_x = (args.row2_extra_x_cm / 100.0) if xy[0] >= 0.55 else 0.0
                gx = xy[0] + CALIB_REL_OFFSET_XY[0] + extra_x
                gy = xy[1] + CALIB_REL_OFFSET_XY[1]
                # 严格左臂安全工作空间护栏（放宽左侧 y 上限至 0.62m，覆盖托盘最左侧一列小牛）
                if not (0.32 <= gx <= 0.78 and 0.02 <= gy <= 0.62):
                    continue
                p_grasp = np.array([gx, gy, z_grasp], dtype=np.float64)
                z_hover = min(1.22, z_grasp + args.hover_cm / 100.0)
                p_hover = np.array([gx, gy, z_hover], dtype=np.float64)
                p_entry = np.array([max(0.26, gx - 0.14), gy, z_hover], dtype=np.float64)
                q_grasp, err_g, _ = kin.solve_ik_tip(p_grasp, R_grasp, CALIB_COW_GRASP_Q, max_iter=80, rot_weight=0.25)
                q_hover, err_h, _ = kin.solve_ik_tip(p_hover, R_grasp, q_grasp, max_iter=90, rot_weight=0.05)
                q_entry, err_e, _ = kin.solve_ik_tip(p_entry, R_grasp, q_hover, max_iter=90, rot_weight=0.04)
                if err_g > 0.018 or err_h > 0.025:
                    continue
                # 两级排位优先级：优先抓取离机器人更近的后两排（cow_x <= 0.66m），
                # 同排内优先从最左侧（gy 最大）开始抓，依次向右、向前推进
                row_tier = 0 if xy[0] <= 0.66 else 1
                dist_rank = (row_tier, round(xy[0], 2), -round(gy, 3))
                tier_tag = "NEAR_2_ROWS" if row_tier == 0 else "FAR_ROW"
                print(
                    f"  [CAND #{idx} {tier_tag}] score={c['score']:.3f} uv=({u:.1f},{v:.1f}) -> "
                    f"cow_xy=({xy[0]:.3f},{xy[1]:.3f}) -> grasp=({gx:.3f},{gy:.3f},{z_grasp:.3f})m "
                    f"hover_z={z_hover:.3f}m ik_g={err_g*1000:.1f}mm ik_h={err_h*1000:.1f}mm",
                    flush=True,
                )
                if best_plan is None or dist_rank < best_plan["rank"]:
                    best_plan = {
                        "rank": dist_rank,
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
                print("[Step 2] 所有检测到的蓝色小牛均超出左臂安全可达范围，安全中止。", flush=True)
                break

            print(
                f"[Step 2] LOCKED nearest blue_cow ({used_p}) score={best_plan['cand']['score']:.3f} | "
                f"grasp_tip={best_plan['p_grasp'].round(3).tolist()}m (ik={best_plan['err_g']*1000:.1f}mm)",
                flush=True,
            )

            if not is_live:
                print("\n>>> [DRY_RUN_OK] 蓝色小牛标定相对位姿视觉定位与 IK 校验通过（未下发运动）。", flush=True)
                break

            # 3. 先在抬高 +5cm 后的高空入口位（hover=+14cm）就位 -> 高空水平伸爪到小牛正上方 -> 垂直平稳下探 -> 合爪
            if best_plan["q_entry"] is not None:
                print(f"[Step 3a/5] Raising to high entry (+{args.hover_cm:.1f}cm clearance) before extending...", flush=True)
                st0 = r.set_joint_positions(best_plan["q_entry"], ["left_arm"], [], True, args.speed, 12.0)
                if st0 != ControlStatus.SUCCESS:
                    raise RuntimeError(f"High entry move failed: {st0}")
                time.sleep(0.08)

            print(f"[Step 3b/5] Extending horizontally at +{args.hover_cm:.1f}cm above target cow...", flush=True)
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

            grasped, ginfo = verify_grasp_3way(r, target_color="blue", min_width_mm=3.5, max_width_mm=86.0)
            print(
                f"  -> [3-WAY GRASP CHECK] grasped={grasped} | "
                f"width={ginfo['width_mm']}mm(ok={ginfo['width_ok']}) "
                f"effort={ginfo['effort']}(ok={ginfo['effort_ok']}) "
                f"vision(d405={ginfo['z_d405_cm']}cm,col={ginfo['color_r']},ok={ginfo['vision_ok']})",
                flush=True,
            )

            if grasped:
                print("[RETREAT] 三路判别确认已夹住蓝色小牛！继续抬离并安全回 START_Q（保持闭合不松爪）...", flush=True)
                st_ret = safe_lift_retreat_and_return(
                    r, kin, lift_m=0.04, collinear_y_m=0.22,
                    post_collinear_lift_m=0.12, open_gripper_after_lift=False,
                )
                time.sleep(0.25)
                grasped_f, ginfo_f = verify_grasp_3way(r, target_color="blue", min_width_mm=3.5, max_width_mm=86.0)
                print(
                    f"[RETREAT DONE] status={st_ret} | grasped={grasped_f} "
                    f"width={ginfo_f['width_mm']}mm effort={ginfo_f['effort']} vision_ok={ginfo_f['vision_ok']}（保持闭合不松开）",
                    flush=True,
                )
                if grasped_f:
                    print("\n>>> [SUCCESS] 蓝色小牛抓取成功并保持在初始位姿！", flush=True)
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
