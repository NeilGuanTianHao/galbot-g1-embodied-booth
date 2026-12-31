#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Galbot G1 视觉手部对齐 + 腕部力矩感应自动松爪 一体化交付控制系统
适配设备：G1 SN=R001GBDDAAAE0706（192.168.31.167），支持 --arm left / --arm right

完整闭环流程：
1. 【就位与自动去皮】
   - 启动指定手臂控制器，低速（0.25 rad/s）摆到“大臂竖直向下 + 小臂水平向前 90° + 夹爪水平共线”交付基准位姿；
   - 在基准位姿静止 0.6 秒，对本侧腕部六维传感器自动去皮，采集初始基准 (τ0, F0)。
2. 【视觉对齐 + 腕部握紧并行监测】
   - 视觉通道（100% 保留 0706 低延迟柔顺版）：
     固定 240×180 StereoSGBM + 肤色/高度/防误锁过滤 + 2 帧防跳点确认 + One-Euro Filter(1.1, 1.2)
     + 精确解析解临界阻尼平滑(ωn=11.0) + 滞回死区(1.8°/0.7°) + 自适应软速 + ±30° 对称安全扇区；
   - 腕部力矩/力通道（基于 3 人实测 CSV 提炼的不变量规则）：
     实时计算去皮后的三维力矩模长 ||Δτ|| 与三维力模长 ||ΔF||；
     * 惯性防甩落护栏：当手臂正在高速转动（|smooth_v3| > 0.25 rad/s）时暂停触发计时，防止惯性误松爪；
     * 慢速基线跟踪：静止且无人接触（||Δτ|| < 0.08 Nm 且 ||ΔF|| < 0.8 N）时微慢自适应更新基线，
       自动抵消手臂转到不同偏航角时极微小的重力分量变化；
     * 触发判据：(||Δτ|| >= 0.35 Nm 或 ||ΔF|| >= 3.0 N) 连续持续 >= 0.25 s。
3. 【冻结手臂 + 自动松爪交付】
   - 检测到人手握紧玩偶后，立即停止手臂转动指令并平滑打开本侧夹爪（0.10 m, 0.08 m/s）完成交付；
   - 默认交付一次后安全释放退出；传 --loop 可在 3 秒后重新去皮进入下一轮交付。

运行方式（在机器人 Orin 上）：
  # 只读测试（不动手臂不松爪，同时打印视觉跟踪角与腕部力矩/触发状态）
  python3 -u /home/galbot/g1_tools/hand_track_and_release.py --arm left --dry-run

  # 实机完整交付（左臂 / 右臂）
  python3 -u /home/galbot/g1_tools/hand_track_and_release.py --arm left --live --speed 1.3
  python3 -u /home/galbot/g1_tools/hand_track_and_release.py --arm right --live --speed 1.3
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

import cv2
import numpy as np
from galbot_sdk.g1 import (
    ControlStatus,
    GalbotMotion,
    GalbotOneFoxtrotSensor,
    GalbotRobot,
    SensorType,
)


# ============================================================
# 0706 实机标定 URDF 双臂交付参数（左右对称 ±30°）
# ============================================================

ARM_PROFILES = {
    "left": {
        "group": "left_arm",
        "ee_link": "left_arm_end_effector_mount_link",
        "wrist_sensor": GalbotOneFoxtrotSensor.LEFT_WRIST_FORCE,
        "gripper": "left_gripper",
        "base_pose": [1.0559, -1.5706, -0.5287, -1.5713, 0.0, 0.0, 0.0],
        "yaw_min_deg": -30.0,
        "yaw_max_deg": 30.0,
        "shoulder_xy_default": (0.1092, 0.2062),
        "ee_z_default": 0.9385,
    },
    "right": {
        "group": "right_arm",
        "ee_link": "right_arm_end_effector_mount_link",
        "wrist_sensor": GalbotOneFoxtrotSensor.RIGHT_WRIST_FORCE,
        "gripper": "right_gripper",
        "base_pose": [-1.0624, 1.5691, 0.5362, 1.5763, 0.0, 0.0, 0.0],
        "yaw_min_deg": -30.0,
        "yaw_max_deg": 30.0,
        "shoulder_xy_default": (0.1079, -0.2086),
        "ee_z_default": 0.9394,
    },
}

STEREO_BASELINE_M = 0.06017


# ============================================================
# 滤波器与工具函数
# ============================================================

class OneEuroFilter:
    def __init__(self, min_cutoff=1.1, beta=1.2, d_cutoff=1.0):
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
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _median(vals):
    s = sorted(vals)
    return s[len(s) // 2]


# ============================================================
# 腕部力矩/力人手握紧检测器（含摆臂惯性防误触 + 慢速基线跟踪）
# ============================================================

class WristGraspReleaseDetector:
    def __init__(self, torque_th_nm=0.35, force_th_n=3.0, hold_s=0.25, adapt_alpha=0.03):
        self.torque_th_nm = float(torque_th_nm)
        self.force_th_n = float(force_th_n)
        self.hold_s = float(hold_s)
        self.adapt_alpha = float(adapt_alpha)
        self.base_t = [0.0, 0.0, 0.0]
        self.base_f = [0.0, 0.0, 0.0]
        self.above_since = None

    def tare(self, robot: GalbotRobot, sensor, samples=12, interval_s=0.05):
        """在基准位姿夹持玩偶静止状态下自动去皮"""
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
        self.base_t = [_median(txs), _median(tys), _median(tzs)]
        self.base_f = [_median(fxs), _median(fys), _median(fzs)]
        self.above_since = None
        return tuple(self.base_t), tuple(self.base_f)

    def update(self, data, now=None, arm_moving_fast=False):
        """
        返回: (triggered: bool, dt_norm: float, df_norm: float, hold_elapsed: float)
        - arm_moving_fast=True 时（高速摆臂中）暂停触发计时，防止惯性误松爪
        - 静止且无接触时极慢自适应更新基线，消除不同偏航角下的微小重力偏移
        """
        if now is None:
            now = time.monotonic()
        if not data or not data.get("torque") or not data.get("force"):
            self.above_since = None
            return False, 0.0, 0.0, 0.0

        t, f = data["torque"], data["force"]
        tx, ty, tz = float(t["x"]), float(t["y"]), float(t["z"])
        fx, fy, fz = float(f["x"]), float(f["y"]), float(f["z"])

        dtx = tx - self.base_t[0]
        dty = ty - self.base_t[1]
        dtz = tz - self.base_t[2]
        dfx = fx - self.base_f[0]
        dfy = fy - self.base_f[1]
        dfz = fz - self.base_f[2]

        dt_norm = math.sqrt(dtx * dtx + dty * dty + dtz * dtz)
        df_norm = math.sqrt(dfx * dfx + dfy * dfy + dfz * dfz)

        if arm_moving_fast:
            self.above_since = None
            return False, dt_norm, df_norm, 0.0

        # 确认无人接触时，以极小系数缓慢吸收不同偏航角下的零偏/重力微漂
        if dt_norm < 0.08 and df_norm < 0.8:
            a = self.adapt_alpha
            self.base_t[0] += a * dtx
            self.base_t[1] += a * dty
            self.base_t[2] += a * dtz
            self.base_f[0] += a * dfx
            self.base_f[1] += a * dfy
            self.base_f[2] += a * dfz

        if dt_norm >= self.torque_th_nm or df_norm >= self.force_th_n:
            if self.above_since is None:
                self.above_since = now
            held = now - self.above_since
            return (held >= self.hold_s), dt_norm, df_norm, held

        self.above_since = None
        return False, dt_norm, df_norm, 0.0


# ============================================================
# 纯 OpenCV 头部双目人手 3D 检测器（0706 固定 240×180 适配版）
# ============================================================

class StereoHandDetector:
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

        self.bg_gray = None
        self.bg_depth = None

        self.locked_xyz = None
        self.locked_time = 0.0
        self.pending_xyz = None
        self.pending_hits = 0
        self.jump_xyz = None
        self.jump_hits = 0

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

        ycrcb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2YCrCb)
        skin_ycrcb = cv2.inRange(ycrcb, (35, 133, 77), (245, 178, 127))
        hsv = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2HSV)
        skin_hsv1 = cv2.inRange(hsv, (0, 25, 45), (25, 220, 255))
        skin_hsv2 = cv2.inRange(hsv, (165, 25, 45), (180, 220, 255))
        skin_mask = cv2.bitwise_and(skin_ycrcb, cv2.bitwise_or(skin_hsv1, skin_hsv2))

        depth_ok = (depth >= self.depth_min) & (depth <= self.depth_max)
        if self.bg_depth is not None and self.bg_gray is not None:
            fg_depth = (self.bg_depth - depth) > 0.08
            fg_gray = cv2.absdiff(gl, self.bg_gray) > 18
            depth_mask = (depth_ok & (fg_depth | fg_gray)).astype(np.uint8) * 255
        else:
            depth_mask = depth_ok.astype(np.uint8) * 255

        cand_mask = cv2.bitwise_and(skin_mask, depth_mask)
        cand_mask = cv2.morphologyEx(cand_mask, cv2.MORPH_OPEN, self.kernel)
        cand_mask = cv2.morphologyEx(cand_mask, cv2.MORPH_CLOSE, self.kernel)

        contours, _ = cv2.findContours(cand_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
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
# 主控制循环（视觉对齐 + 握紧自动松爪 连续一体化）
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Galbot G1 视觉手部对齐 + 腕部力矩自动松爪一体化控制")
    parser.add_argument("--arm", choices=["left", "right"], default="left", help="选择交付手臂 (left / right)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="实机完整闭环：视觉对齐 + 握紧自动松爪（默认）")
    mode.add_argument("--dry-run", action="store_true", help="只读联调：仅打印跟踪角度与力矩触发，不动臂不松爪")

    # 视觉对齐参数（与 0706 低延迟柔顺版一致）
    parser.add_argument("--speed", type=float, default=1.3, help="最大关节速度 rad/s（自适应软速上限，默认 1.3）")
    parser.add_argument("--deadzone-deg", type=float, default=1.8, help="静止起动滞回死区（度，默认 1.8）")
    parser.add_argument("--stop-deg", type=float, default=0.7, help="跟随到位停止阈值（度，默认 0.7）")
    parser.add_argument("--z-min", type=float, default=0.55, help="有效人手世界高度下限 m（默认 0.55）")
    parser.add_argument("--z-max", type=float, default=1.25, help="有效人手世界高度上限 m（默认 1.25）")
    parser.add_argument("--min-x", type=float, default=0.65, help="有效人手前方距离下限 m（默认 0.65）")
    parser.add_argument("--bg-sub", action="store_true", help="开启启动时静态背景减除（仅在启动前 1 秒前方无人时使用）")
    parser.add_argument("--use-motion-fk", action="store_true", help="启用 GalbotMotion FK 覆写默认肩部坐标")
    parser.add_argument("--save-debug", default="/tmp/hand_track_debug.jpg", help="保存最新视觉调试图路径")

    # 腕部力矩自动松爪参数（基于 3 人实测 CSV 规律）
    parser.add_argument("--torque-th", type=float, default=0.35, help="去皮力矩模长松爪阈值 Nm（默认 0.35）")
    parser.add_argument("--force-th", type=float, default=3.0, help="去皮力模长松爪阈值 N（默认 3.0）")
    parser.add_argument("--hold-s", type=float, default=0.25, help="握紧持续防抖时间 s（默认 0.25）")
    parser.add_argument("--open-width", type=float, default=0.10, help="松爪目标宽度 m（默认 0.10）")
    parser.add_argument("--open-speed", type=float, default=0.08, help="松爪速度 m/s（默认 0.08）")
    parser.add_argument("--require-hand-seen", action="store_true", help="仅在视觉曾识别到人手后才允许触发松爪")
    parser.add_argument("--loop", action="store_true", help="松爪后不退出，3 秒后回正并重新去皮继续下一轮交付")
    parser.add_argument("--duration", type=float, default=0.0, help="最大运行时长（秒），0 表示持续直到交付完成或 Ctrl+C")
    args = parser.parse_args()

    is_live = not bool(args.dry_run)
    max_speed = max(0.25, min(float(args.speed), 2.0))
    start_deadzone_rad = math.radians(max(0.8, float(args.deadzone_deg)))
    stop_deadzone_rad = math.radians(max(0.3, min(float(args.stop_deg), float(args.deadzone_deg) * 0.6)))

    prof = ARM_PROFILES[args.arm]
    arm_group = prof["group"]
    wrist_sensor = prof["wrist_sensor"]
    gripper = prof["gripper"]
    base_pose = list(prof["base_pose"])
    q3_base = base_pose[2]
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
            raise RuntimeError("机器人处于充电状态，拒绝进入实机交付模式")

        # 相机内外参与实时基线
        intr_l = r.get_camera_intrinsic(SensorType.HEAD_LEFT_CAMERA)
        K_left = intr_l["K"]
        ext_pose, _ = r.get_sensor_extrinsic(SensorType.HEAD_LEFT_CAMERA, "base_link")
        ext_pose_r, _ = r.get_sensor_extrinsic(SensorType.HEAD_RIGHT_CAMERA, "base_link")
        cam_pos = np.array(ext_pose[:3], dtype=np.float64)
        cam_R = quat_to_R(*ext_pose[3:7])
        baseline_m = float(np.linalg.norm(np.array(ext_pose[:3]) - np.array(ext_pose_r[:3])))
        if not (0.03 <= baseline_m <= 0.15):
            baseline_m = STEREO_BASELINE_M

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
            f"yaw_sector=[{prof['yaw_min_deg']:+.0f}°, {prof['yaw_max_deg']:+.0f}°] "
            f"release=(||dT||>={args.torque_th}Nm or ||dF||>={args.force_th}N, hold={args.hold_s}s)",
            flush=True,
        )

        # 1. 实机模式先低速摆到交付基准位姿
        last_sent_q3 = q3_base
        if is_live:
            st_c = r.start_controller(arm_group)
            print(f"start_controller({arm_group}) -> {st_c}", flush=True)
            time.sleep(0.3)
            print("Step 1/3: Moving to delivery base pose (0.25 rad/s)...", flush=True)
            st_b = r.set_joint_positions(base_pose, [arm_group], [], True, 0.25, 25.0)
            if st_b != ControlStatus.SUCCESS:
                raise RuntimeError(f"Failed to move to base pose: {st_b}")
            q_now = [float(v) for v in r.get_joint_positions(joint_groups=[arm_group])]
            last_sent_q3 = q_now[2]
            time.sleep(0.3)

        # 2. 腕部六维传感器自动去皮
        wrist_det = WristGraspReleaseDetector(
            torque_th_nm=args.torque_th,
            force_th_n=args.force_th,
            hold_s=args.hold_s,
        )
        print("Step 2/3: Auto-taring wrist sensor (~0.6s, keep doll still)...", flush=True)
        bt, bf = wrist_det.tare(r, wrist_sensor)
        print(
            f"Wrist tared: Base_T=({bt[0]:+.3f},{bt[1]:+.3f},{bt[2]:+.3f})Nm "
            f"Base_F=({bf[0]:+.1f},{bf[1]:+.1f},{bf[2]:+.1f})N",
            flush=True,
        )

        # 3. 初始化双目手部检测器与平滑控制器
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
            print(f"Background calibrated with {len(bg_pairs)} frames", flush=True)

        flt = OneEuroFilter(min_cutoff=1.1, beta=1.2, d_cutoff=1.0)
        smooth_q3 = last_sent_q3
        smooth_v3 = 0.0
        smooth_t = time.monotonic()
        is_tracking_move = False
        t_last_cmd = 0.0
        hand_ever_seen = False

        t_start = time.monotonic()
        t_last_log = t_start
        t_last_dbg = 0.0
        frames = 0
        hits = 0
        deliveries = 0

        print("Step 3/3: Hand tracking + torque auto-release ACTIVE! (Ctrl+C to stop)", flush=True)

        while not stop_flag:
            now = time.monotonic()
            if args.duration > 0 and (now - t_start) >= args.duration:
                break

            # ---- A. 视觉手部对齐通道 ----
            pkt_l = r.get_rgb_data(SensorType.HEAD_LEFT_CAMERA)
            pkt_r = r.get_rgb_data(SensorType.HEAD_RIGHT_CAMERA)
            img_l = decode_rgb(pkt_l)
            img_r = decode_rgb(pkt_r)

            yaw_deg_raw = None
            yaw_filt_rad = None
            info = {}
            hand_xyz = None
            dbg_img = None

            if img_l is not None and img_r is not None:
                yaw_cur = q3_base - last_sent_q3
                ee_xyz = np.array([
                    shoulder_x + 0.47 * math.cos(yaw_cur),
                    shoulder_y + 0.47 * math.sin(yaw_cur),
                    ee_z_ref,
                ], dtype=np.float64)

                save_now = (now - t_last_dbg) >= 0.5
                hand_xyz, dbg_img, info = detector.detect(
                    img_l, img_r, cam_pos, cam_R, now=now, debug=save_now, ee_xyz=ee_xyz
                )
                frames += 1

                if hand_xyz is not None:
                    hits += 1
                    hand_ever_seen = True
                    dx = float(hand_xyz[0]) - shoulder_x
                    dy = float(hand_xyz[1]) - shoulder_y
                    yaw_raw = math.atan2(dy, dx)
                    yaw_deg_raw = math.degrees(yaw_raw)
                    yaw_clamped_deg = max(prof["yaw_min_deg"], min(prof["yaw_max_deg"], yaw_deg_raw))
                    yaw_filt_rad = flt(math.radians(yaw_clamped_deg), now)
                    q3_raw_target = max(q3_min, min(q3_max, q3_base - yaw_filt_rad))

                    # 精确解析解二阶临界阻尼平滑（ωn = 11.0 rad/s）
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

                    err_q3 = abs(q3_target - last_sent_q3)
                    if not is_tracking_move:
                        if err_q3 >= start_deadzone_rad:
                            is_tracking_move = True
                    else:
                        if err_q3 <= stop_deadzone_rad and abs(smooth_v3) < 0.05:
                            is_tracking_move = False

                    if is_live and is_tracking_move and (now - t_last_cmd) >= 0.035 and err_q3 >= stop_deadzone_rad:
                        dyn_speed = max(0.35, min(max_speed, 0.35 + 3.2 * err_q3))
                        cmd = base_pose[:]
                        cmd[2] = q3_target
                        st = r.set_joint_positions(cmd, [arm_group], [], False, dyn_speed, 5.0)
                        if st == ControlStatus.SUCCESS:
                            last_sent_q3 = q3_target
                            t_last_cmd = now
                else:
                    smooth_v3 *= 0.7

            # ---- B. 腕部力矩/力握紧监测通道（带高速摆臂惯性护栏） ----
            wrist_data = r.get_force_sensor_data(wrist_sensor, calibrated=False)
            arm_moving_fast = (abs(smooth_v3) > 0.25) or ((now - t_last_cmd) < 0.15 and is_tracking_move)
            can_arm_release = (not args.require_hand_seen) or hand_ever_seen
            triggered, dt_norm, df_norm, held = wrist_det.update(
                wrist_data,
                now=now,
                arm_moving_fast=(arm_moving_fast or not can_arm_release),
            )

            if dbg_img is not None and args.save_debug:
                txt = (
                    f"YAW={yaw_deg_raw:+.1f}deg | dT={dt_norm:.2f}Nm dF={df_norm:.1f}N"
                    if yaw_deg_raw is not None
                    else f"NO HAND | dT={dt_norm:.2f}Nm dF={df_norm:.1f}N"
                )
                cv2.putText(dbg_img, txt, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                cv2.imwrite(args.save_debug, dbg_img)
                t_last_dbg = now

            if (now - t_last_log) >= 0.4 or held > 0:
                fps = frames / max(now - t_start, 1e-3)
                if hand_xyz is not None:
                    print(
                        f"[{now - t_start:5.1f}s] FPS={fps:4.1f} [{info.get('state','')}] "
                        f"yaw={yaw_deg_raw:+5.1f}° q3={last_sent_q3:.3f} | "
                        f"||dT||={dt_norm:.3f}Nm ||dF||={df_norm:4.1f}N hold={held:.2f}s"
                        f"{' (MOVING)' if arm_moving_fast else ''}",
                        flush=True,
                    )
                else:
                    print(
                        f"[{now - t_start:5.1f}s] FPS={fps:4.1f} NO_HAND | "
                        f"||dT||={dt_norm:.3f}Nm ||dF||={df_norm:4.1f}N hold={held:.2f}s",
                        flush=True,
                    )
                t_last_log = now

            # ---- C. 检测到人手握紧 -> 冻结手臂 + 自动松爪交付 ----
            if triggered:
                deliveries += 1
                cur_yaw_deg = math.degrees(q3_base - last_sent_q3)
                print(
                    f"\n>>> [交付触发 #{deliveries}] 识别到人手握紧玩偶！"
                    f" 对准偏航={cur_yaw_deg:+.1f}°, ||dT||={dt_norm:.3f} Nm, ||dF||={df_norm:.2f} N, 持续={held:.2f}s",
                    flush=True,
                )
                if is_live:
                    st_g = r.set_gripper_command(gripper, args.open_width, args.open_speed, 10.0, True)
                    time.sleep(0.15)
                    gs = r.get_gripper_state(gripper)
                    w_mm = f"{gs.width * 1000:.1f} mm" if gs is not None else "N/A"
                    print(f">>> 已自动松开 {gripper}: status={st_g}, 当前宽度={w_mm}", flush=True)
                else:
                    print(f">>> [DRY_RUN] 模拟松开 {gripper} 成功（未实际动作）", flush=True)

                if not args.loop:
                    break

                print("3 秒后回正基准位姿并重新去皮，等待下一轮交付...", flush=True)
                time.sleep(3.0)
                if not stop_flag:
                    if is_live:
                        r.set_joint_positions(base_pose, [arm_group], [], True, 0.3, 20.0)
                        last_sent_q3 = q3_base
                        smooth_q3 = q3_base
                        smooth_v3 = 0.0
                        is_tracking_move = False
                        time.sleep(0.3)
                    flt.reset()
                    wrist_det.tare(r, wrist_sensor)
                    hand_ever_seen = False
                    print("已回正并重新去皮，继续等待下一轮交付...", flush=True)

        elapsed = time.monotonic() - t_start
        print(
            f"DONE: deliveries={deliveries}, frames={frames}, hits={hits}, avg_fps={frames / max(elapsed, 1e-3):.1f}",
            flush=True,
        )
    finally:
        r.request_shutdown()
        r.wait_for_shutdown()
        r.destroy()


if __name__ == "__main__":
    main()
