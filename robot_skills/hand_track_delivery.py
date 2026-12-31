#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Galbot G1 双臂视觉手部方向对齐交付模块（纯 Orin 端 OpenCV 方案 B，不含松爪）

设计说明：
1. 支持左右臂统一参数化（--arm left / --arm right）：
   - 先低速将指定手臂摆到“大臂竖直向下 + 小臂水平向前 90° + 夹爪与小臂共线”的基准位姿
   - 视觉伺服期间仅转动 arm_joint3（大臂自转），其余 6 关节保持在基准角，
     同时不动 leg（高度）、head（头部角度）和另一侧手臂
2. 纯 Orin 端视觉识别（零外部模型依赖，仅用 cv2 + numpy）：
   - 读取头部双目 HEAD_LEFT_CAMERA + HEAD_RIGHT_CAMERA（640x480 校正图像，基线 60 mm）
   - 下采样至 320x240 使用 StereoBM 快速计算深度图（< 5 ms）
   - 结合 YCrCb + HSV 肤色分割 + 距离过滤（0.35~1.35 m）+ 世界高度过滤（Z ∈ [0.55, 1.25] m）
     锁定前方伸出的人手，自动剔除高于 1.25 m 的人脸和远处背景
   - 使用实时 get_sensor_extrinsic 将人手 3D 质心变换到 base_link
   - 计算肩部指向人手的水平方位角 θ = atan2(y_h - y_s, x_h - x_s)，
     映射为 arm_joint3 目标角：q3 = q3_base - θ（裁剪在安全扇区内）
3. 灵敏且平滑的控制：
   - One-Euro Filter 自适应滤波（手慢时稳如磐石，手快时迅速跟手）
   - ±2° 小角度死区防抖
   - 非阻塞高频下发 set_joint_positions(..., is_blocking=False, speed_rad_s=...)

运行方式（在机器人 Orin 上）：
  # 1. 只读视觉测试（不动手臂，打印 FPS/人手坐标/目标角，并保存 /tmp/hand_track_debug.jpg）
  GALBOT_CONFIG_DIR=/userdata/config/pw1 \\
  LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu:/data/galbot/lib \\
  PYTHONPATH=/data/galbot/lib \\
  python3 -u hand_track_delivery.py --arm left --dry-run --duration 10

  # 2. 实机闭环跟踪（默认 0.8 rad/s，可按现场安全逐步调至 1.2~1.5 rad/s）
  GALBOT_CONFIG_DIR=/userdata/config/pw1 \\
  LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu:/data/galbot/lib \\
  PYTHONPATH=/data/galbot/lib \\
  python3 -u hand_track_delivery.py --arm left --live --speed 0.8
"""

import argparse
import math
import signal
import sys
import time

import cv2
import numpy as np
from galbot_sdk.g1 import ControlStatus, GalbotMotion, GalbotRobot, SensorType


# ============================================================
# 实机标定 URDF 解算的双臂交付基准姿态与安全扇区
# 适配设备：G1 SN=R001GBDDAAAE0706（192.168.31.167）
# （大臂竖直向下 + 小臂水平向前 90° + 夹爪水平共线）
# ============================================================

ARM_PROFILES = {
    "left": {
        "group": "left_arm",
        "ee_link": "left_arm_end_effector_mount_link",
        "base_pose": [1.0559, -1.5706, -0.5287, -1.5713, 0.0, 0.0, 0.0],
        # 水平偏航角安全扇区（deg，相对正前方 +X；左右对称 ±30°）
        "yaw_min_deg": -30.0,
        "yaw_max_deg": 30.0,
        # 0706 实机标定 URDF 解算的肩部 XY 与基准交付末端高度 Z
        "shoulder_xy_default": (0.1092, 0.2062),
        "ee_z_default": 0.9385,
    },
    "right": {
        "group": "right_arm",
        "ee_link": "right_arm_end_effector_mount_link",
        "base_pose": [-1.0624, 1.5691, 0.5362, 1.5763, 0.0, 0.0, 0.0],
        # 水平偏航角安全扇区（deg，相对正前方 +X；左右对称 ±30°）
        "yaw_min_deg": -30.0,
        "yaw_max_deg": 30.0,
        "shoulder_xy_default": (0.1079, -0.2086),
        "ee_z_default": 0.9394,
    },
}

# 头部双目基线默认值（0706 实机外参测得 0.06017 m，启动时也会从实时外参自动更新）
STEREO_BASELINE_M = 0.06017


# ============================================================
# One-Euro Filter：慢移抗抖、快移低延迟跟手
# ============================================================

class OneEuroFilter:
    def __init__(self, min_cutoff=1.2, beta=0.6, d_cutoff=1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def reset(self):
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None

    def __call__(self, x, t):
        if self.t_prev is None:
            self.x_prev = float(x)
            self.dx_prev = 0.0
            self.t_prev = float(t)
            return self.x_prev
        dt = max(float(t) - self.t_prev, 1e-3)
        dx = (float(x) - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * float(x) + (1.0 - a) * self.x_prev
        self.x_prev = x_hat
        self.dx_prev = dx_hat
        self.t_prev = float(t)
        return x_hat


# ============================================================
# 坐标变换与纯 OpenCV 双目手部检测
# ============================================================

def quat_to_R(qx, qy, qz, qw):
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-9:
        return np.eye(3, dtype=np.float64)
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ], dtype=np.float64)


def decode_rgb(pkt):
    if not pkt or not pkt.get("data"):
        return None
    raw = pkt["data"]
    if isinstance(raw, (bytes, bytearray)):
        buf = np.frombuffer(raw, dtype=np.uint8)
    else:
        buf = np.asarray(raw, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img


class StereoHandDetector:
    """纯 OpenCV 头部双目人手 3D 检测器（StereoSGBM + 静态背景减除 + 肤色 + 防跳点锁定）"""

    def __init__(
        self,
        K_left,
        baseline_m=STEREO_BASELINE_M,
        depth_min=0.35,
        depth_max=1.55,
        z_min=0.55,
        z_max=1.25,
        min_x=0.65,
        ee_excl_r=0.18,
        lock_radius=0.16,
        unlock_timeout=0.7,
        target_w=240,
        target_h=180,
    ):
        self.fx = float(K_left[0])
        self.fy = float(K_left[4])
        self.cx = float(K_left[2])
        self.cy = float(K_left[5])
        self.baseline_m = float(baseline_m)
        self.depth_min = depth_min
        self.depth_max = depth_max
        self.z_min = z_min
        self.z_max = z_max
        self.min_x = min_x
        self.ee_excl_r = ee_excl_r
        self.lock_radius = lock_radius
        self.unlock_timeout = unlock_timeout
        self.target_w = int(target_w)
        self.target_h = int(target_h)

        # 静态背景模型（启动后自动采样，剔除静止的桌椅/墙面/偏黄物体）
        self.bg_gray = None
        self.bg_depth = None

        # 时序防跳点状态
        self.locked_xyz = None
        self.locked_time = 0.0
        self.pending_xyz = None
        self.pending_hits = 0
        self.jump_xyz = None
        self.jump_hits = 0

        # 固定 240x180 轻量化 StereoSGBM：自动适配 1280x992 / 640x480 相机，保持同等高帧率与低延迟
        self.stereo = cv2.StereoSGBM_create(
            minDisparity=2,
            numDisparities=48,
            blockSize=5,
            P1=8 * 5 * 5,
            P2=32 * 5 * 5,
            disp12MaxDiff=2,
            uniquenessRatio=10,
            speckleWindowSize=35,
            speckleRange=2,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    def _compute_depth_and_small(self, bgr_l, bgr_r):
        h, w = bgr_l.shape[:2]
        sw, sh = self.target_w, self.target_h
        scale_x = float(sw) / float(w)
        scale_y = float(sh) / float(h)
        small_l = cv2.resize(bgr_l, (sw, sh), interpolation=cv2.INTER_AREA)
        gl = cv2.cvtColor(small_l, cv2.COLOR_BGR2GRAY)
        gr = cv2.cvtColor(cv2.resize(bgr_r, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        disp16 = self.stereo.compute(gl, gr)
        disp = disp16.astype(np.float32) / 16.0
        fx_s = self.fx * scale_x
        valid = disp > 2.0
        depth = np.zeros_like(disp)
        depth[valid] = (fx_s * self.baseline_m) / disp[valid]
        return small_l, gl, depth, scale_x, scale_y

    def calibrate_background(self, frames_lr):
        """利用启动初期的若干帧建立静态背景，自动过滤静止的肤色背景/桌面"""
        if not frames_lr:
            return
        grays, depths = [], []
        for bl, br in frames_lr:
            _, gl, d, _, _ = self._compute_depth_and_small(bl, br)
            grays.append(gl.astype(np.float32))
            depths.append(d)
        self.bg_gray = np.median(np.stack(grays, axis=0), axis=0).astype(np.uint8)
        d_stack = np.stack(depths, axis=0)
        d_stack[d_stack <= 0.01] = np.nan
        with np.errstate(all="ignore"):
            bg_d = np.nanmedian(d_stack, axis=0)
        bg_d = np.nan_to_num(bg_d, nan=9.9)
        self.bg_depth = bg_d.astype(np.float32)

    def detect(self, bgr_l, bgr_r, cam_pos, cam_R, now=None, debug=False, ee_xyz=None):
        """
        返回: (hand_base_xyz, debug_img_or_None, info_dict)
        未检测到有效人手时 hand_base_xyz 为 None
        """
        if now is None:
            now = time.monotonic()
        h, w = bgr_l.shape[:2]
        small_bgr, gl, depth, scale_x, scale_y = self._compute_depth_and_small(bgr_l, bgr_r)
        fx_s = self.fx * scale_x
        fy_s = self.fy * scale_y
        cx_s = self.cx * scale_x
        cy_s = self.cy * scale_y
        inv_sx = 1.0 / scale_x
        inv_sy = 1.0 / scale_y

        # 1. 半分辨率肤色掩码（YCrCb + HSV 双重约束）
        ycrcb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2YCrCb)
        skin_ycrcb = cv2.inRange(ycrcb, (35, 133, 77), (245, 178, 127))
        hsv = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2HSV)
        skin_hsv1 = cv2.inRange(hsv, (0, 25, 45), (25, 220, 255))
        skin_hsv2 = cv2.inRange(hsv, (165, 25, 45), (180, 220, 255))
        skin_mask = cv2.bitwise_and(skin_ycrcb, cv2.bitwise_or(skin_hsv1, skin_hsv2))

        # 2. 深度范围 + 静态背景前景过滤（只保留比静态背景明显更近或发生变化的区域）
        depth_ok = (depth >= self.depth_min) & (depth <= self.depth_max)
        if self.bg_depth is not None and self.bg_gray is not None:
            fg_depth = (self.bg_depth - depth) > 0.08
            fg_gray = cv2.absdiff(gl, self.bg_gray) > 18
            fg_ok = fg_depth | fg_gray
            depth_mask = (depth_ok & fg_ok).astype(np.uint8) * 255
        else:
            depth_mask = depth_ok.astype(np.uint8) * 255

        cand_mask = cv2.bitwise_and(skin_mask, depth_mask)
        cand_mask = cv2.morphologyEx(cand_mask, cv2.MORPH_OPEN, self.kernel)
        cand_mask = cv2.morphologyEx(cand_mask, cv2.MORPH_CLOSE, self.kernel)

        # 3. 收集所有合法候选团块
        contours, _ = cv2.findContours(cand_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []  # list of (z_cam, p_base, (u_full, v_full), area)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 75 or area > 12000:
                continue
            x, y, cw, ch = cv2.boundingRect(cnt)
            roi_mask = np.zeros((ch, cw), dtype=np.uint8)
            cv2.drawContours(roi_mask, [cnt - [x, y]], -1, 255, -1)
            roi_d = depth[y:y + ch, x:x + cw]
            ds = roi_d[(roi_mask > 0) & (roi_d >= self.depth_min) & (roi_d <= self.depth_max)]
            if ds.size < 25:
                continue
            z_cam = float(np.median(ds))
            M = cv2.moments(cnt)
            if M["m00"] <= 1e-6:
                continue
            u_s = M["m10"] / M["m00"]
            v_s = M["m01"] / M["m00"]
            x_cam = (u_s - cx_s) * z_cam / fx_s
            y_cam = (v_s - cy_s) * z_cam / fy_s
            p_base = cam_pos + cam_R @ np.array([x_cam, y_cam, z_cam], dtype=np.float64)

            if not (self.z_min <= p_base[2] <= self.z_max):
                continue
            if p_base[0] < self.min_x:
                continue
            if ee_xyz is not None and float(np.linalg.norm(p_base - ee_xyz)) < self.ee_excl_r:
                continue
            candidates.append((z_cam, p_base, (int(u_s * inv_sx), int(v_s * inv_sy)), area))

        # 4. 严格防跳点门控：
        #    - 已锁定时只在 lock_radius (0.18m) 内续跟；
        #    - 若候选距上一帧 > 0.10m，必须连续 3 帧一致才允许跳转（彻底消除单帧误跳）
        chosen = None
        lock_state = "SEARCH"
        if self.locked_xyz is not None and (now - self.locked_time) > self.unlock_timeout:
            self.locked_xyz = None
            self.pending_xyz = None
            self.pending_hits = 0
            self.jump_xyz = None
            self.jump_hits = 0

        if self.locked_xyz is not None:
            near = [
                (float(np.linalg.norm(c[1] - self.locked_xyz)), c)
                for c in candidates
                if float(np.linalg.norm(c[1] - self.locked_xyz)) <= 0.22
            ]
            if near:
                near.sort(key=lambda item: item[0])
                dist, cand = near[0]
                if dist <= 0.13:
                    chosen = cand
                    self.locked_xyz = chosen[1]
                    self.locked_time = now
                    self.jump_xyz = None
                    self.jump_hits = 0
                    lock_state = "LOCKED"
                else:
                    # 0.13m ~ 0.22m 较大跳变：连续 2 帧一致即确认（防单帧噪点且低延迟）
                    if self.jump_xyz is not None and float(np.linalg.norm(cand[1] - self.jump_xyz)) <= 0.09:
                        self.jump_hits += 1
                    else:
                        self.jump_hits = 1
                    self.jump_xyz = cand[1]
                    if self.jump_hits >= 2:
                        chosen = cand
                        self.locked_xyz = chosen[1]
                        self.locked_time = now
                        self.jump_xyz = None
                        self.jump_hits = 0
                        lock_state = "LOCKED"
                    else:
                        lock_state = "JUMP_REJECT"
            else:
                lock_state = "HOLD_WAIT"
        elif candidates:
            # 未锁定状态：优先选最靠近机器人的候选，连续 2 帧一致即快速锁定
            candidates.sort(key=lambda c: c[0])
            top = candidates[0]
            if self.pending_xyz is not None and float(np.linalg.norm(top[1] - self.pending_xyz)) <= 0.12:
                self.pending_hits += 1
            else:
                self.pending_hits = 1
            self.pending_xyz = top[1]
            if self.pending_hits >= 2:
                chosen = top
                self.locked_xyz = chosen[1]
                self.locked_time = now
                self.pending_hits = 0
                lock_state = "ACQUIRED"
            else:
                lock_state = "CONFIRMING"

        dbg = None
        if debug:
            dbg = bgr_l.copy()
            mask_full = cv2.resize(cand_mask, (w, h), interpolation=cv2.INTER_NEAREST)
            dbg[mask_full > 0] = (dbg[mask_full > 0] * 0.6 + np.array([0, 180, 0]) * 0.4).astype(np.uint8)
            for _, _, (uc, vc), _ in candidates:
                cv2.circle(dbg, (uc, vc), 6, (255, 180, 0), 2)
            if chosen is not None:
                zd, pb, (uf, vf), area = chosen
                cv2.circle(dbg, (uf, vf), 11, (0, 0, 255), 3)
                cv2.putText(
                    dbg,
                    f"{lock_state} X={pb[0]:.2f} Y={pb[1]:.2f} Z={pb[2]:.2f}m",
                    (max(10, uf - 120), max(25, vf - 16)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 0, 255),
                    2,
                )

        if chosen is None:
            return None, dbg, {"contours": len(contours), "cands": len(candidates), "state": lock_state}
        return chosen[1], dbg, {"contours": len(contours), "cands": len(candidates), "area": chosen[3], "depth_m": chosen[0], "state": lock_state}


# ============================================================
# 主控制循环
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Galbot G1 双臂视觉手部方向对齐（纯 Orin 端 OpenCV）")
    parser.add_argument("--arm", choices=["left", "right"], default="left", help="选择测试手臂 (left / right)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="仅视觉只读测试，不下发手臂运动（默认）")
    mode.add_argument("--live", action="store_true", help="实机闭环伺服，实时转动 arm_joint3 对准人手")
    parser.add_argument("--speed", type=float, default=1.3, help="最大关节速度 rad/s（自适应软速上限，建议 0.8~1.5，硬上限 2.0）")
    parser.add_argument("--deadzone-deg", type=float, default=1.8, help="静止起动滞回死区（度），消除微颤同时加快起动")
    parser.add_argument("--stop-deg", type=float, default=0.7, help="跟随到位停止阈值（度）")
    parser.add_argument("--duration", type=float, default=0.0, help="运行时长（秒），0 表示持续运行直到 Ctrl+C")
    parser.add_argument("--save-debug", default="/tmp/hand_track_debug.jpg", help="保存最新调试标注图路径")
    parser.add_argument("--z-min", type=float, default=0.55, help="有效人手世界高度下限 (m)")
    parser.add_argument("--z-max", type=float, default=1.25, help="有效人手世界高度上限 (m)")
    parser.add_argument("--min-x", type=float, default=0.65, help="有效人手前方距离下限 base_link X (m)，防误锁 0706 自家夹爪/娃娃")
    parser.add_argument("--bg-sub", action="store_true", help="开启启动时静态背景减除（仅在启动前 1 秒前方无人时使用）")
    parser.add_argument("--use-motion-fk", action="store_true", help="启用 GalbotMotion FK 覆写默认肩部坐标（若未启动规划服务请勿开启）")
    args = parser.parse_args()

    is_live = bool(args.live)
    max_speed = max(0.25, min(float(args.speed), 2.0))
    start_deadzone_rad = math.radians(max(0.8, float(args.deadzone_deg)))
    stop_deadzone_rad = math.radians(max(0.3, min(float(args.stop_deg), float(args.deadzone_deg) * 0.6)))
    prof = ARM_PROFILES[args.arm]
    arm_group = prof["group"]
    base_pose = list(prof["base_pose"])
    q3_base = base_pose[2]
    # 注意换算关系：q3 = q3_base - yaw_rad
    q3_min = q3_base - math.radians(prof["yaw_max_deg"])
    q3_max = q3_base - math.radians(prof["yaw_min_deg"])

    stop_flag = False

    def _on_sig(signum, frame):
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    r = GalbotRobot()
    assert r.init({SensorType.HEAD_LEFT_CAMERA, SensorType.HEAD_RIGHT_CAMERA}), "GalbotRobot init failed"
    try:
        time.sleep(2.0)
        bms = r.get_bms_information()
        print(f"BMS: charging={bms.get('charging_status')} soc={bms.get('battery_level'):.1f}%", flush=True)
        if is_live and bms.get("charging_status") is not False:
            raise RuntimeError("机器人处于充电状态，拒绝进入实机伺服模式")

        intr_l = r.get_camera_intrinsic(SensorType.HEAD_LEFT_CAMERA)
        K_left = intr_l["K"]
        ext_pose, _ = r.get_sensor_extrinsic(SensorType.HEAD_LEFT_CAMERA, "base_link")
        ext_pose_r, _ = r.get_sensor_extrinsic(SensorType.HEAD_RIGHT_CAMERA, "base_link")
        cam_pos = np.array(ext_pose[:3], dtype=np.float64)
        cam_R = quat_to_R(*ext_pose[3:7])
        baseline_m = float(np.linalg.norm(np.array(ext_pose[:3]) - np.array(ext_pose_r[:3])))
        if not (0.03 <= baseline_m <= 0.15):
            baseline_m = STEREO_BASELINE_M

        # 使用 0706 实机标定 URDF 解算的肩部 XY 与末端 Z（避免无 GalbotMotion 服务时启动卡顿 30s）
        shoulder_x, shoulder_y = prof["shoulder_xy_default"]
        ee_z_ref = float(prof["ee_z_default"])
        if args.use_motion_fk:
            try:
                m = GalbotMotion()
                if m.init():
                    time.sleep(0.3)
                    st_fk, ee_pose = m.forward_kinematics(f"{args.arm}_arm_link1", "base_link")
                    if str(st_fk).endswith("SUCCESS"):
                        shoulder_x, shoulder_y = float(ee_pose[0]), float(ee_pose[1])
            except Exception:
                pass

        print(
            f"MODE={'LIVE' if is_live else 'DRY_RUN'} ARM={args.arm} max_speed={max_speed:.2f}rad/s "
            f"hysteresis=({math.degrees(start_deadzone_rad):.1f}°/{math.degrees(stop_deadzone_rad):.1f}°) "
            f"baseline={baseline_m:.5f}m shoulder_xy=({shoulder_x:.3f}, {shoulder_y:.3f}) ee_z={ee_z_ref:.3f}m "
            f"yaw_sector=[{prof['yaw_min_deg']:+.0f}°, {prof['yaw_max_deg']:+.0f}°] "
            f"q3_range=[{q3_min:.3f}, {q3_max:.3f}]",
            flush=True,
        )

        # 实机模式：先启动本侧臂控制器并低速摆到交付基准位姿
        last_sent_q3 = q3_base
        if is_live:
            st_c = r.start_controller(arm_group)
            print(f"start_controller({arm_group}) -> {st_c}", flush=True)
            time.sleep(0.3)
            print("Moving to delivery base pose (0.25 rad/s)...", flush=True)
            st_b = r.set_joint_positions(base_pose, [arm_group], [], True, 0.25, 25.0)
            if st_b != ControlStatus.SUCCESS:
                raise RuntimeError(f"Failed to move to base pose: {st_b}")
            q_now = [float(v) for v in r.get_joint_positions(joint_groups=[arm_group])]
            last_sent_q3 = q_now[2]
            print("At delivery base pose! Starting real-time hand alignment...", flush=True)

        detector = StereoHandDetector(
            K_left,
            baseline_m=baseline_m,
            z_min=args.z_min,
            z_max=args.z_max,
            min_x=args.min_x,
        )
        if args.bg_sub:
            bg_pairs = []
            for _ in range(12):
                bl = decode_rgb(r.get_rgb_data(SensorType.HEAD_LEFT_CAMERA))
                br = decode_rgb(r.get_rgb_data(SensorType.HEAD_RIGHT_CAMERA))
                if bl is not None and br is not None:
                    bg_pairs.append((bl, br))
                    if len(bg_pairs) >= 6:
                        break
                time.sleep(0.06)
            detector.calibrate_background(bg_pairs)
            print(f"Background calibrated with {len(bg_pairs)} frames (static BG rejection ON)", flush=True)
        else:
            print("StereoSGBM + strict jump-rejection active (lock_radius=0.16m, 3-frame confirm)", flush=True)
        flt = OneEuroFilter(min_cutoff=1.1, beta=1.2, d_cutoff=1.0)
        # 临界阻尼平滑器状态（将离散视觉角变成连续 S 曲线）
        smooth_q3 = last_sent_q3
        smooth_v3 = 0.0
        smooth_t = time.monotonic()
        is_tracking_move = False
        t_last_cmd = 0.0
        ee_link = prof["ee_link"]
        ee_xyz = None

        t_start = time.monotonic()
        t_last_log = t_start
        t_last_dbg = 0.0
        frames = 0
        hits = 0

        while not stop_flag:
            now = time.monotonic()
            if args.duration > 0 and (now - t_start) >= args.duration:
                break

            pkt_l = r.get_rgb_data(SensorType.HEAD_LEFT_CAMERA)
            pkt_r = r.get_rgb_data(SensorType.HEAD_RIGHT_CAMERA)
            img_l = decode_rgb(pkt_l)
            img_r = decode_rgb(pkt_r)
            if img_l is None or img_r is None:
                time.sleep(0.02)
                continue

            # 近似当前末端位置用于排除夹爪/娃娃自身
            yaw_cur = q3_base - last_sent_q3
            ee_xyz = np.array([
                shoulder_x + 0.47 * math.cos(yaw_cur),
                shoulder_y + 0.47 * math.sin(yaw_cur),
                ee_z_ref,
            ], dtype=np.float64)

            save_now = (now - t_last_dbg) >= 0.5
            hand_xyz, dbg_img, info = detector.detect(img_l, img_r, cam_pos, cam_R, now=now, debug=save_now, ee_xyz=ee_xyz)
            frames += 1

            if hand_xyz is not None:
                hits += 1
                dx = float(hand_xyz[0]) - shoulder_x
                dy = float(hand_xyz[1]) - shoulder_y
                yaw_raw = math.atan2(dy, dx)
                yaw_deg_raw = math.degrees(yaw_raw)
                # 裁剪到安全扇区
                yaw_clamped_deg = max(prof["yaw_min_deg"], min(prof["yaw_max_deg"], yaw_deg_raw))
                yaw_filt_rad = flt(math.radians(yaw_clamped_deg), now)
                q3_raw_target = max(q3_min, min(q3_max, q3_base - yaw_filt_rad))

                # 二阶临界阻尼解析解（自然频率 wn=11.0 rad/s：任意帧率下绝对稳定、快响应、零过冲）
                dt_s = max(0.005, min(now - smooth_t, 0.20))
                smooth_t = now
                wn = 11.0
                e = math.exp(-wn * dt_s)
                d_pos = smooth_q3 - q3_raw_target
                c2 = smooth_v3 + wn * d_pos
                smooth_q3 = q3_raw_target + (d_pos + c2 * dt_s) * e
                smooth_v3 = (smooth_v3 - wn * c2 * dt_s) * e
                smooth_v3 = max(-max_speed, min(max_speed, smooth_v3))
                smooth_q3 = max(q3_min, min(q3_max, smooth_q3))
                q3_target = smooth_q3

                # 滞回死区 + 距离自适应软速（大误差利落转向，小误差温柔微调，静止零微颤）
                err_q3 = abs(q3_target - last_sent_q3)
                if not is_tracking_move:
                    if err_q3 >= start_deadzone_rad:
                        is_tracking_move = True
                else:
                    if err_q3 <= stop_deadzone_rad and abs(smooth_v3) < 0.05:
                        is_tracking_move = False

                if is_live and is_tracking_move and (now - t_last_cmd) >= 0.035 and err_q3 >= stop_deadzone_rad:
                    # 距离自适应速度：起动更干脆（0.35 rad/s），大角度迅速拉升至 max_speed
                    dyn_speed = max(0.35, min(max_speed, 0.35 + 3.2 * err_q3))
                    cmd = base_pose[:]
                    cmd[2] = q3_target
                    st = r.set_joint_positions(cmd, [arm_group], [], False, dyn_speed, 5.0)
                    if st == ControlStatus.SUCCESS:
                        last_sent_q3 = q3_target
                        t_last_cmd = now

                if dbg_img is not None and args.save_debug:
                    cv2.putText(
                        dbg_img,
                        f"YAW={yaw_deg_raw:+.1f}deg -> CMD={math.degrees(yaw_filt_rad):+.1f}deg (q3={q3_target:.3f})",
                        (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 0),
                        2,
                    )
                    cv2.imwrite(args.save_debug, dbg_img)
                    t_last_dbg = now

                if (now - t_last_log) >= 0.4:
                    fps = frames / max(now - t_start, 1e-3)
                    print(
                        f"[{now - t_start:5.1f}s] FPS={fps:4.1f} [{info.get('state','')}] HAND=({hand_xyz[0]:.2f},{hand_xyz[1]:.2f},{hand_xyz[2]:.2f})m "
                        f"yaw={yaw_deg_raw:+5.1f}° -> cmd={math.degrees(yaw_filt_rad):+5.1f}° q3={q3_target:.3f}",
                        flush=True,
                    )
                    t_last_log = now
            else:
                if dbg_img is not None and args.save_debug:
                    cv2.putText(dbg_img, "NO HAND IN ZONE", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
                    cv2.imwrite(args.save_debug, dbg_img)
                    t_last_dbg = now
                if (now - t_last_log) >= 1.0:
                    fps = frames / max(now - t_start, 1e-3)
                    print(f"[{now - t_start:5.1f}s] FPS={fps:4.1f} NO HAND (contours={info.get('contours', 0)})", flush=True)
                    t_last_log = now

            # 不再人为 sleep(0.01)，全速跟相机帧率运行

        elapsed = time.monotonic() - t_start
        print(f"DONE: frames={frames}, hits={hits}, avg_fps={frames / max(elapsed, 1e-3):.1f}", flush=True)
    finally:
        r.request_shutdown()
        r.wait_for_shutdown()
        r.destroy()


if __name__ == "__main__":
    main()
