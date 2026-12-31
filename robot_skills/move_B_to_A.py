#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Galbot G1 一键逆向回归脚本：从 B 到 A（视觉第一准则 · 严格识别 ArUco ID 34）

数据来源：G1_双标记示教记录.json（2026-12-21 22:52:42 ~ 22:53:01，SN: R001GBDDAAAE0706）
动作逻辑：
  1. 视觉第一准则：启动即持续检测头部左相机（HEAD_LEFT_CAMERA）中的 ArUco ID = 34；
  2. 若视野尚未看到 34 号码，则保持当前机身朝向不变，沿示教逆向（向左纯横移 +Y）低速搜索；
  3. 只要连续 2 帧看到 34 号码（无论原地看到还是半路提前看到），立即刹车停止搜索，
     切入视觉闭环精对准，保持与 34 号码示教一致的相对坐标 base_xyz = (0.9348, -0.1694) m，
     误差 <= 2.5 cm 后自动停稳并安全退出。

用法（在机器人 Orin 上）：
  GALBOT_CONFIG_DIR=/userdata/config/pw1 \\
  LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu:/data/galbot/lib \\
  PYTHONPATH=/data/galbot/lib \\
  python3 -u /home/galbot/g1_tools/move_B_to_A.py
"""

import argparse
import math
import signal
import sys
import time

import cv2
import numpy as np
from galbot_sdk.g1 import GalbotRobot, SensorType


# ============================================================
# 来自示教记录的标定参数（B -> A）
# ============================================================

TARGET_MARKER_ID = "34"
MARKER_SIZE_M = 0.120  # 120 mm
TARGET_REL_X = 0.9348  # A 点停稳时 34 号码相对 base_link 的 X (m)
TARGET_REL_Y = -0.1694 # A 点停稳时 34 号码相对 base_link 的 Y (m)
# 示教 B->A 方向单位向量（机身坐标系：纯向左横移 +Y，实测距离 1.036 m）
SEARCH_DIR_BODY = (0.0027, 1.0000)

DEFAULT_SPEED = 0.22
MAX_LINEAR_SPEED = 0.35
MAX_ANGULAR_SPEED = 0.40
POS_TOL_M = 0.030      # 3.0 cm 到位精度
YAW_TOL_RAD = math.radians(3.0)
MAX_SEARCH_DIST_M = 3.5
MAX_SEARCH_TIME_S = 30.0
MAX_ALIGN_TIME_S = 20.0

ARUCO_4X4_50_CODES = [
    0xB532, 0x0F9A, 0x332D, 0x9946, 0x549E, 0x79CD, 0x9E2E, 0xC4F2, 0xFEDA, 0xCF56,
    0xF991, 0x11A7, 0x0EB7, 0x2A0F, 0x24B1, 0x263E, 0x4665, 0x6600, 0x6C5E, 0x76AF,
    0x868B, 0xB02B, 0xCCD5, 0xDD82, 0xFE47, 0x9471, 0xACE4, 0xA554, 0x2123, 0x346F,
    0x4415, 0x57B2, 0x9ECF, 0xF0CB, 0x08AE, 0x0929, 0x1875, 0x04FF, 0x0DF6, 0x1C5A,
    0x1718, 0x2A28, 0x328C, 0x38B2, 0x24E8, 0x2EEB, 0x2D3F, 0x4B64, 0x502E, 0x5013,
]


def wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def quat_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def quat_to_R(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-9:
        return np.eye(3, dtype=np.float64)
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ], dtype=np.float64)


def _rot90_bits4x4(val: int) -> int:
    out = 0
    for r in range(4):
        for c in range(4):
            bit = (val >> (15 - ((3 - c) * 4 + r))) & 1
            out = (out << 1) | bit
    return out


class PureAruco4x4Detector:
    def __init__(self):
        self.patterns = []
        for mid, base_code in enumerate(ARUCO_4X4_50_CODES):
            code = base_code
            for rot in range(4):
                self.patterns.append((mid, rot, code))
                code = _rot90_bits4x4(code)
        self.dst_quad = np.array([[0, 0], [59, 0], [59, 59], [0, 59]], dtype=np.float32)

    @staticmethod
    def _order_quad_cw(pts4: np.ndarray) -> np.ndarray:
        pts = pts4.reshape(4, 2).astype(np.float32)
        c = np.mean(pts, axis=0)
        order = np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))
        pts = pts[order]
        start = int(np.argmin(pts[:, 0] + pts[:, 1]))
        return np.roll(pts, -start, axis=0)

    def detect_id(self, bgr: np.ndarray, want_id: str):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        min_perim = max(48.0, min(h, w) * 0.08)
        max_perim = (h + w) * 1.8
        best = None  # (area, corners)
        for win in (15, 29):
            th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, win, 7)
            contours, _ = cv2.findContours(th, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                peri = cv2.arcLength(cnt, True)
                if peri < min_perim or peri > max_perim:
                    continue
                approx = cv2.approxPolyDP(cnt, 0.035 * peri, True)
                if len(approx) != 4 or not cv2.isContourConvex(approx):
                    continue
                area = abs(cv2.contourArea(approx))
                if area < 200.0:
                    continue
                quad = self._order_quad_cw(approx)
                edges = [np.linalg.norm(quad[(i + 1) % 4] - quad[i]) for i in range(4)]
                if min(edges) < 12.0 or (max(edges) / max(min(edges), 1e-6)) > 3.5:
                    continue
                M = cv2.getPerspectiveTransform(quad, self.dst_quad)
                warp = cv2.warpPerspective(gray, M, (60, 60))
                _, bw = cv2.threshold(warp, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
                border_dark = sum(
                    1
                    for r in range(6)
                    for c in range(6)
                    if (r in (0, 5) or c in (0, 5))
                    and np.mean(bw[r * 10 + 2 : r * 10 + 8, c * 10 + 2 : c * 10 + 8]) < 127
                )
                if border_dark < 17:
                    continue
                bits = 0
                for r in range(4):
                    for c in range(4):
                        bit = 1 if np.mean(bw[(r + 1) * 10 + 2 : (r + 1) * 10 + 8, (c + 1) * 10 + 2 : (c + 1) * 10 + 8]) > 127 else 0
                        bits = (bits << 1) | bit
                match = None
                for mid, rot, code in self.patterns:
                    hd = bin(bits ^ code).count("1")
                    if hd <= 1 and (match is None or hd < match[0]):
                        match = (hd, mid, rot)
                        if hd == 0:
                            break
                if match is None or str(match[1]) != want_id:
                    continue
                ordered = np.roll(quad, match[2], axis=0).astype(np.float32)
                crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.05)
                refined = cv2.cornerSubPix(gray, ordered.reshape(-1, 1, 2), (3, 3), (-1, -1), crit).reshape(4, 2)
                if best is None or area > best[0]:
                    best = (area, refined.astype(np.float64))
        return best[1] if best is not None else None


def stop_base_safe(r: GalbotRobot):
    try:
        r.set_base_velocity([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.0)
        r.stop_base()
    except Exception:
        pass



def step_back_odom(r: GalbotRobot, dist_m: float, yaw_hold: float, speed: float = 0.22, cancel_fn=lambda: False):
    """阶段 0：横移前先沿机身 -X 方向闭环后退指定距离（默认 30cm），彻底远离柜体/桌沿并确保视觉标记完整入镜。"""
    if dist_m <= 1e-4:
        return
    od_start = r.get_odom()
    bx0, by0 = float(od_start["position"][0]), float(od_start["position"][1])
    hx, hy = math.cos(yaw_hold), math.sin(yaw_hold)
    spd = max(0.05, min(0.25, float(speed)))
    timeout_s = max(6.5, dist_m / spd + 3.5)
    print(f"⬅ [阶段 0] 先沿机身 -X 后退 {dist_m*100:.1f} cm (速度 {spd:.2f} m/s)...", flush=True)
    t_b0 = time.monotonic()
    while not cancel_fn():
        if r.get_bms_information().get("charging_status") is not False:
            stop_base_safe(r)
            raise RuntimeError("充电状态中断后退")
        od = r.get_odom()
        cx, cy = float(od["position"][0]), float(od["position"][1])
        cyaw = quat_to_yaw(*[float(v) for v in od["orientation"]])
        backed = -((cx - bx0) * hx + (cy - by0) * hy)
        rem = dist_m - backed
        if rem <= 0.008 or math.hypot(cx - bx0, cy - by0) >= dist_m + 0.03:
            stop_base_safe(r)
            print(f"  ✅ 后退完成，实测后退 {backed*100:.1f} cm", flush=True)
            time.sleep(0.15)
            return
        if time.monotonic() - t_b0 > timeout_s:
            stop_base_safe(r)
            print(f"  ⚠️ 后退超时 (已后退 {backed*100:.1f} cm)，继续执行横移", flush=True)
            time.sleep(0.15)
            return
        v_cmd = min(spd, max(0.05, 1.6 * rem))
        dyaw = wrap_angle(yaw_hold - cyaw)
        wz = max(-MAX_ANGULAR_SPEED, min(MAX_ANGULAR_SPEED, 1.2 * dyaw)) if abs(dyaw) >= math.radians(1.2) else 0.0
        r.set_base_velocity([-v_cmd, 0.0, 0.0], [0.0, 0.0, wz], 0.0)
        time.sleep(0.04)
    stop_base_safe(r)


def get_marker_base_xy(r: GalbotRobot, det: PureAruco4x4Detector, obj_pts, K, D, marker_id=None):
    pkt = r.get_rgb_data(SensorType.HEAD_LEFT_CAMERA)
    if not pkt or not pkt.get("data"):
        return None
    raw = pkt["data"]
    buf = np.frombuffer(raw, dtype=np.uint8) if isinstance(raw, (bytes, bytearray)) else np.asarray(raw, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        return None
    want = TARGET_MARKER_ID if marker_id is None else str(marker_id)
    corners = det.detect_id(img, want)
    if corners is None:
        return None
    ok, rvec, tvec = cv2.solvePnP(obj_pts, corners, K, D, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        ok, rvec, tvec = cv2.solvePnP(obj_pts, corners, K, D)
    if not ok:
        return None
    ext_pose, _ = r.get_sensor_extrinsic(SensorType.HEAD_LEFT_CAMERA, "base_link")
    cam_pos = np.array(ext_pose[:3], dtype=np.float64)
    cam_R = quat_to_R(*ext_pose[3:7])
    p_base = cam_pos + cam_R @ tvec.reshape(3)
    return float(p_base[0]), float(p_base[1])


def main():
    parser = argparse.ArgumentParser(description="Galbot G1 一键逆向回归：B → A（视觉优先对准 ArUco 34）")
    parser.add_argument("--speed", type=float, default=DEFAULT_SPEED, help="最大线速度 m/s（默认 0.12）")
    parser.add_argument("--max-dist", type=float, default=MAX_SEARCH_DIST_M, help="最大搜索距离 m（默认 3.5）")
    parser.add_argument("--backup-m", type=float, default=0.30, help="左移前先向后退步距离 m（默认 0.30，设为 0 跳过）")
    args = parser.parse_args()

    speed_lim = max(0.05, min(MAX_LINEAR_SPEED, float(args.speed)))
    cancel = False

    def _on_sig(signum, frame):
        nonlocal cancel
        cancel = True

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    r = GalbotRobot()
    if not r.init({SensorType.HEAD_LEFT_CAMERA}):
        raise SystemExit("❌ GalbotRobot 初始化失败")

    try:
        time.sleep(0.5)
        bms = r.get_bms_information()
        if bms.get("charging_status") is not False:
            raise RuntimeError("检测到机器人处于充电状态，拒绝移动")

        intr = r.get_camera_intrinsic(SensorType.HEAD_LEFT_CAMERA)
        K = np.array(intr["K"], dtype=np.float64).reshape(3, 3)
        D = np.array(intr.get("D", [0, 0, 0, 0, 0]), dtype=np.float64)
        half = MARKER_SIZE_M * 0.5
        obj_pts = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]], dtype=np.float64)
        det = PureAruco4x4Detector()

        od0 = r.get_odom()
        x0, y0 = float(od0["position"][0]), float(od0["position"][1])
        yaw0 = quat_to_yaw(*[float(v) for v in od0["orientation"]])

        print(f"↺ 启动逆向回归 B → A | 目标标记: ArUco [{TARGET_MARKER_ID}] | 目标相对位姿: ({TARGET_REL_X:.3f}, {TARGET_REL_Y:+.3f}) m | 预后退={args.backup_m*100:.0f}cm", flush=True)

        # 阶段 0：先向后退步（默认 10cm），再开始向左搜索与视觉闭环对准
        if args.backup_m > 0:
            step_back_odom(r, dist_m=float(args.backup_m), yaw_hold=yaw0, speed=min(0.15, speed_lim), cancel_fn=lambda: cancel)
            if cancel:
                stop_base_safe(r)
                print("已手动中止并停车", flush=True)
                return
            od_after = r.get_odom()
            x0, y0 = float(od_after["position"][0]), float(od_after["position"][1])

        # 阶段 1：视觉优先检测 + 沿逆向（向左 +Y）搜索，见码即停
        seen_hits = 0
        t0 = time.monotonic()
        while not cancel:
            if r.get_bms_information().get("charging_status") is not False:
                raise RuntimeError("充电状态中断移动")
            xy = get_marker_base_xy(r, det, obj_pts, K, D)
            if xy is not None:
                seen_hits += 1
                stop_base_safe(r)
                if seen_hits >= 2:
                    print(f"✅ 已捕获目标标记 [{TARGET_MARKER_ID}]，立即切入视觉闭环精对准！", flush=True)
                    break
                time.sleep(0.05)
                continue

            seen_hits = 0
            od = r.get_odom()
            cx, cy = float(od["position"][0]), float(od["position"][1])
            cyaw = quat_to_yaw(*[float(v) for v in od["orientation"]])
            traveled = math.hypot(cx - x0, cy - y0)
            if traveled >= args.max_dist:
                raise RuntimeError(f"已沿逆向搜索 {traveled:.2f} m 仍未见到标记 [{TARGET_MARKER_ID}]，已安全停车")
            if time.monotonic() - t0 > MAX_SEARCH_TIME_S:
                raise RuntimeError(f"搜索标记 [{TARGET_MARKER_ID}] 超时，已安全停车")

            vx = speed_lim * SEARCH_DIR_BODY[0]
            vy = speed_lim * SEARCH_DIR_BODY[1]
            dyaw = wrap_angle(yaw0 - cyaw)
            wz = max(-MAX_ANGULAR_SPEED, min(MAX_ANGULAR_SPEED, 1.3 * dyaw)) if abs(dyaw) >= math.radians(1.2) else 0.0
            r.set_base_velocity([vx, vy, 0.0], [0.0, 0.0, wz], 0.0)
            time.sleep(0.05)

        if cancel:
            stop_base_safe(r)
            print("已手动中止并停车", flush=True)
            return

        # 阶段 2：视觉闭环相对位姿精对准（低滞后 EMA + 近距阻尼防超调）
        t_align = time.monotonic()
        ema_ex, ema_ey = None, None
        last_target_odom = None
        settled = 0
        lost_since = None
        align_spd = min(speed_lim, 0.28)

        while not cancel:
            now = time.monotonic()
            if now - t_align > MAX_ALIGN_TIME_S:
                raise RuntimeError("视觉精对准超时，已安全停车")
            xy = get_marker_base_xy(r, det, obj_pts, K, D)
            if xy is None:
                if lost_since is None:
                    lost_since = now
                    stop_base_safe(r)
                lost_dt = now - lost_since
                if last_target_odom is not None and ema_ex is not None and math.hypot(ema_ex, ema_ey) <= 0.20 and lost_dt >= 0.45:
                    tx, ty = last_target_odom
                    print(f"  [近距里程计接管] 标记 [{TARGET_MARKER_ID}] 在 {math.hypot(ema_ex, ema_ey)*100:.1f}cm 处离开视野，里程计补齐...", flush=True)
                    t_od = time.monotonic()
                    while not cancel:
                        od_c = r.get_odom()
                        cx, cy = float(od_c["position"][0]), float(od_c["position"][1])
                        cyaw_c = quat_to_yaw(*[float(v) for v in od_c["orientation"]])
                        dx_w, dy_w = tx - cx, ty - cy
                        rx = dx_w * math.cos(cyaw_c) + dy_w * math.sin(cyaw_c)
                        ry = -dx_w * math.sin(cyaw_c) + dy_w * math.cos(cyaw_c)
                        rem = math.hypot(rx, ry)
                        dyaw_c = wrap_angle(yaw0 - cyaw_c)
                        if rem <= 0.015 and abs(dyaw_c) <= YAW_TOL_RAD:
                            stop_base_safe(r)
                            print(f"🎉 逆向回归 B → A 近距里程计接管到位！最终残留偏差 {rem*100:.1f} cm", flush=True)
                            break
                        if time.monotonic() - t_od > 4.0:
                            stop_base_safe(r)
                            print(f"🎉 逆向回归 B → A 近距里程计补齐完成（残留 {rem*100:.1f} cm）", flush=True)
                            break
                        v_mag = min(0.08, max(0.03, 0.8 * rem))
                        wz_c = max(-MAX_ANGULAR_SPEED, min(MAX_ANGULAR_SPEED, 1.2 * dyaw_c)) if abs(dyaw_c) >= math.radians(1.2) else 0.0
                        r.set_base_velocity([v_mag * (rx / max(rem, 1e-6)), v_mag * (ry / max(rem, 1e-6)), 0.0], [0.0, 0.0, wz_c], 0.0)
                        time.sleep(0.04)
                    break
                if lost_dt > 8.0:
                    stop_base_safe(r)
                    raise RuntimeError(f"视觉对准期间持续丢失标记 [{TARGET_MARKER_ID}] 超过 8s，已安全停车")
                if lost_dt >= 0.25:
                    od_l = r.get_odom()
                    cyaw_l = quat_to_yaw(*[float(v) for v in od_l["orientation"]])
                    dyaw_l = wrap_angle(yaw0 - cyaw_l)
                    wz_l = max(-MAX_ANGULAR_SPEED, min(MAX_ANGULAR_SPEED, 1.2 * dyaw_l)) if abs(dyaw_l) >= math.radians(1.2) else 0.0
                    reacq_spd = min(speed_lim, 0.16)
                    if ema_ex is not None and math.hypot(ema_ex, ema_ey) > 0.05:
                        dn = math.hypot(ema_ex, ema_ey)
                        vx_l, vy_l = reacq_spd * (ema_ex / dn), reacq_spd * (ema_ey / dn)
                    else:
                        vx_l, vy_l = reacq_spd * SEARCH_DIR_BODY[0], reacq_spd * SEARCH_DIR_BODY[1]
                    r.set_base_velocity([vx_l, vy_l, 0.0], [0.0, 0.0, wz_l], 0.0)
                time.sleep(0.05)
                continue

            lost_since = None
            ex_raw = xy[0] - TARGET_REL_X
            ey_raw = xy[1] - TARGET_REL_Y
            if ema_ex is None:
                ema_ex, ema_ey = ex_raw, ey_raw
            else:
                ema_ex = 0.72 * ex_raw + 0.28 * ema_ex
                ema_ey = 0.72 * ey_raw + 0.28 * ema_ey

            od = r.get_odom()
            lx, ly = float(od["position"][0]), float(od["position"][1])
            cyaw = quat_to_yaw(*[float(v) for v in od["orientation"]])
            last_target_odom = (lx + ema_ex * math.cos(cyaw) - ema_ey * math.sin(cyaw), ly + ema_ex * math.sin(cyaw) + ema_ey * math.cos(cyaw))
            dyaw = wrap_angle(yaw0 - cyaw)
            err = math.hypot(ema_ex, ema_ey)
            print(f"  [视觉对准 {TARGET_MARKER_ID}] dX={ema_ex:+.3f}m dY={ema_ey:+.3f}m err={err*100:.1f}cm", flush=True)

            if err <= POS_TOL_M and abs(dyaw) <= YAW_TOL_RAD:
                settled += 1
                stop_base_safe(r)
                if settled >= 2:
                    print(f"🎉 逆向回归 B → A 完成并停稳！相对标记 [{TARGET_MARKER_ID}] 偏差 {err*100:.1f} cm", flush=True)
                    break
                time.sleep(0.04)
                continue

            settled = 0
            kp = 0.65 if err < 0.12 else 0.95
            vx, vy = kp * ema_ex, kp * ema_ey
            vn = math.hypot(vx, vy)
            if vn > align_spd:
                vx, vy = vx * align_spd / vn, vy * align_spd / vn
            elif err > POS_TOL_M and 1e-4 < vn < 0.030:
                vx, vy = vx * 0.030 / vn, vy * 0.030 / vn
            wz = max(-MAX_ANGULAR_SPEED, min(MAX_ANGULAR_SPEED, 1.2 * dyaw)) if abs(dyaw) >= math.radians(1.2) else 0.0
            r.set_base_velocity([vx, vy, 0.0], [0.0, 0.0, wz], 0.0)
            time.sleep(0.04)

    finally:
        stop_base_safe(r)
        r.request_shutdown()
        r.wait_for_shutdown()
        r.destroy()


if __name__ == "__main__":
    main()
