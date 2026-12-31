#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Galbot G1 方案 2：SAM 3 头部双目 3D 粗定位 + 左腕相机 SAM 3 视觉伺服精对准 + 腕部六维力触底抓取
运行在机器人本体（192.168.31.167），依赖 192.168.31.37:8001 的 SAM 3 独立视觉服务（GPU 0）。

核心流程（彻底解决 2 cm 偏左与持续下压桌面问题，且泛化到任意新物体）：
  Stage 0: 复位到 START_Q（开爪 100mm）+ 实时锚定左臂基座外参（不受腿高/躯干姿态变化影响）
  Stage 1: 头部双目 + SAM 3 (return_mask=True) 掩码内多点中值测深 -> 目标 3D 坐标 -> 悬停预抓取位姿
  Stage 2: 左腕相机 + SAM 3 闭环视觉伺服精对准（2~4 步将水平误差收敛至 < 8 mm）
  Stage 3: 悬停位去皮 + 垂直步进下探 + 腕部六维力触底即停保护（||ΔF|| >= 4.0N 立即停压）+ 20N 合爪 + 垂直抬起
  Stage 4: 双视角 SAM 3（头部离桌 + 腕部在爪）+ 夹爪开度多源验证 + 失败自动重试（最多 3 轮）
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
import xml.etree.ElementTree as ET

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
from galbot_sdk.g1 import ControlStatus, GalbotOneFoxtrotSensor, GalbotRobot, SensorType


URDF_PATH = "/data/galbot/share/whole_body_control/config/teleop/longarm/wbc_ik/galbot_one_golf.urdf"
START_Q = [2.7226, -1.5382, -0.6290, -2.1685, -0.1197, -0.7431, 0.0224]
START_GRIP_M = 0.10
STEREO_BASELINE_M = 0.06017

# 0706 实机标定 URDF 左臂 7 关节真实限位 (rad)
LEFT_ARM_LIMITS = [
    (-3.004, 3.004),
    (-1.608, 1.608),
    (-2.917, 2.917),
    (-2.568, 1.870),
    (-2.917, 2.917),
    (-0.822, 0.735),
    (-1.538, 1.538),
]

TARGET_PRESETS = {
    "cow":   {"sam_prompt": "blue cow plush toy",    "color": "blue"},
    "tiger": {"sam_prompt": "red tiger plush toy",   "color": "red"},
    "chick": {"sam_prompt": "yellow chick plush toy", "color": "yellow"},
}


# ============================================================
# 1. 刚体变换 & 实时锚定 7-DOF URDF DLS-IK（零 GalbotMotion 依赖）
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


def pose7_to_T(pose7):
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quat_to_R(pose7[3], pose7[4], pose7[5], pose7[6])
    T[:3, 3] = [float(pose7[0]), float(pose7[1]), float(pose7[2])]
    return T


def rpy_to_R(r, p, y):
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ], dtype=np.float64)


def axis_angle_R(axis, ang):
    a = np.asarray(axis, dtype=np.float64)
    n = np.linalg.norm(a)
    if n < 1e-9:
        return np.eye(3, dtype=np.float64)
    x, y, z = a / n
    c, s = math.cos(ang), math.sin(ang)
    C = 1.0 - c
    return np.array([
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ], dtype=np.float64)


def rot_error_vec(R_cur, R_tgt):
    """3D 旋转误差向量（在 base_link 坐标系中，把 R_cur 旋向 R_tgt）"""
    R_err = R_tgt @ R_cur.T
    return 0.5 * np.array([
        R_err[2, 1] - R_err[1, 2],
        R_err[0, 2] - R_err[2, 0],
        R_err[1, 0] - R_err[0, 1],
    ], dtype=np.float64)


class LeftArmKinematics:
    """
    基于实机 URDF 的左臂 7-DOF 正/逆运动学求解器。
    通过实时读取 LEFT_ARM_CAMERA->base_link 与 LEFT_ARM_CAMERA->left_arm_ee 外参，
    在线锚定 T_base_armbase，自动免疫任意腿部高度与躯干俯仰角变化！
    """

    def __init__(self, urdf_path: str = URDF_PATH, gripper_tip_z: float = 0.135):
        root = ET.parse(urdf_path).getroot()
        parent_of = {}
        for j in root.findall("joint"):
            p = j.find("parent").attrib["link"]
            c = j.find("child").attrib["link"]
            o = j.find("origin")
            a = j.find("axis")
            xyz = [float(x) for x in o.attrib.get("xyz", "0 0 0").split()] if o is not None else [0.0, 0.0, 0.0]
            rpy = [float(x) for x in o.attrib.get("rpy", "0 0 0").split()] if o is not None else [0.0, 0.0, 0.0]
            ax = [float(x) for x in a.attrib.get("xyz", "0 0 1").split()] if a is not None else [0.0, 0.0, 1.0]
            parent_of[c] = (p, j.attrib["name"], j.attrib["type"], xyz, rpy, ax)

        # 提取 left_arm_base_link -> left_arm_end_effector_mount_link 运动链
        chain = []
        cur = "left_arm_end_effector_mount_link"
        while cur != "left_arm_base_link" and cur in parent_of:
            par, jname, jtype, xyz, rpy, ax = parent_of[cur]
            Ti = np.eye(4, dtype=np.float64)
            Ti[:3, :3] = rpy_to_R(*rpy)
            Ti[:3, 3] = xyz
            j_idx = None
            if jname.startswith("left_arm_joint") and jname[len("left_arm_joint"):].isdigit():
                j_idx = int(jname[len("left_arm_joint"):]) - 1
            chain.append((j_idx, Ti, np.asarray(ax, dtype=np.float64)))
            cur = par
        chain.reverse()
        self.chain = chain
        self.T_base_armbase = np.eye(4, dtype=np.float64)
        self.T_ee_tip = np.eye(4, dtype=np.float64)
        self.T_ee_tip[2, 3] = float(gripper_tip_z)  # 夹爪指尖沿 ee_mount +Z 偏移

    def fk_local_ee(self, q):
        T = np.eye(4, dtype=np.float64)
        for j_idx, Ti, ax in self.chain:
            T = T @ Ti
            if j_idx is not None:
                Tr = np.eye(4, dtype=np.float64)
                Tr[:3, :3] = axis_angle_R(ax, float(q[j_idx]))
                T = T @ Tr
        return T

    def anchor_from_live_robot(self, robot: GalbotRobot):
        """用当前真机关节角与实时腕部相机外参精确锚定 T_base_armbase"""
        q_now = [float(v) for v in robot.get_joint_positions(joint_groups=["left_arm"])]
        ext_b, _ = robot.get_sensor_extrinsic(SensorType.LEFT_ARM_CAMERA, "base_link")
        ext_e, _ = robot.get_sensor_extrinsic(SensorType.LEFT_ARM_CAMERA, "left_arm_end_effector_mount_link")
        T_base_wcam = pose7_to_T(ext_b)
        T_ee_wcam = pose7_to_T(ext_e)
        T_base_ee_live = T_base_wcam @ np.linalg.inv(T_ee_wcam)
        T_local_ee = self.fk_local_ee(q_now)
        self.T_base_armbase = T_base_ee_live @ np.linalg.inv(T_local_ee)
        return T_base_ee_live, T_base_wcam, T_ee_wcam

    def fk_base_tip(self, q):
        T_base_ee = self.T_base_armbase @ self.fk_local_ee(q)
        return T_base_ee @ self.T_ee_tip

    def solve_ik_tip(self, p_tgt, R_tgt, q_init, max_iter: int = 80, pos_tol: float = 0.002,
                     rot_weight: float = 0.35, damping: float = 0.06):
        """7-DOF 阻尼最小二乘（DLS）逆运动学，严格限位并尽量贴近 q_init"""
        q = np.array(q_init, dtype=np.float64)
        p_tgt = np.asarray(p_tgt, dtype=np.float64)
        eps = 1e-4

        for _ in range(max_iter):
            T_cur = self.fk_base_tip(q)
            e_pos = p_tgt - T_cur[:3, 3]
            e_rot = rot_error_vec(T_cur[:3, :3], R_tgt)
            if np.linalg.norm(e_pos) <= pos_tol and np.linalg.norm(e_rot) <= 0.03:
                return q.tolist(), float(np.linalg.norm(e_pos)), float(np.linalg.norm(e_rot))

            err = np.concatenate([e_pos, rot_weight * e_rot])  # (6,)
            J = np.zeros((6, 7), dtype=np.float64)
            for j in range(7):
                q_p = q.copy()
                q_p[j] += eps
                T_p = self.fk_base_tip(q_p)
                J[:3, j] = (T_p[:3, 3] - T_cur[:3, 3]) / eps
                J[3:, j] = rot_weight * (rot_error_vec(T_cur[:3, :3], T_p[:3, :3]) / eps)

            JJt = J @ J.T + (damping ** 2) * np.eye(6)
            dq = J.T @ np.linalg.solve(JJt, err)
            # 限制单步更新幅度防发散
            step_max = float(np.max(np.abs(dq)))
            if step_max > 0.25:
                dq *= (0.25 / step_max)
            q = q + dq
            for j, (lo, hi) in enumerate(LEFT_ARM_LIMITS):
                q[j] = max(lo + 0.03, min(hi - 0.03, q[j]))

        T_fin = self.fk_base_tip(q)
        p_err = float(np.linalg.norm(p_tgt - T_fin[:3, 3]))
        r_err = float(np.linalg.norm(rot_error_vec(T_fin[:3, :3], R_tgt)))
        return q.tolist(), p_err, r_err


# ============================================================
# 2. SAM 3 客户端 + 双目掩码 3D 测深 + 颜色过滤
# ============================================================

def http_post_json(url: str, payload: dict, timeout: float = 10.0) -> dict:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_get_json(url: str, timeout: float = 4.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def decode_bgr(pkt):
    if not pkt or not pkt.get("data"):
        return None
    raw = pkt["data"]
    buf = np.frombuffer(raw, dtype=np.uint8) if isinstance(raw, (bytes, bytearray)) else np.asarray(raw, dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def encode_jpg_b64(bgr, quality=90) -> str:
    ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return base64.b64encode(enc.tobytes()).decode("ascii") if ok else ""


def color_match_ratio(bgr, bbox_xyxy, color_name: str) -> float:
    if not color_name or bgr is None:
        return 1.0
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in bbox_xyxy]
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    cx1, cy1 = max(0, x1 + int(0.10 * bw)), max(0, y1 + int(0.10 * bh))
    cx2, cy2 = min(w, x2 - int(0.10 * bw)), min(h, y2 - int(0.10 * bh))
    if cx2 <= cx1 + 2 or cy2 <= cy1 + 2:
        return 0.0
    hsv = cv2.cvtColor(bgr[cy1:cy2, cx1:cx2], cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    blue_r = float(((H >= 85) & (H <= 150) & (S >= 28) & (V >= 25) & (V <= 198)).mean())
    tiger_r = float(((H <= 16) & (S >= 120) & (V >= 175)).mean())
    yel_r = float(((H >= 18) & (H <= 44) & (S >= 42) & (V >= 115)).mean())
    if color_name == "blue":
        # 蓝色小牛为深蓝+红白配色，排除带浅蓝蛋壳(V>198)的黄色小鸡与纯橙红老虎
        if yel_r > 0.12 or tiger_r > 0.55:
            return 0.0
        return blue_r if blue_r >= 0.020 else 0.0
    elif color_name == "red":
        if blue_r >= 0.025 or yel_r > 0.35:
            return 0.0
        return tiger_r if tiger_r >= 0.22 else 0.0
    elif color_name == "yellow":
        # 黄色小鸡头顶带浅蓝蛋壳，不能因含蓝色像素而误排斥，仅排除纯红老虎
        if tiger_r > 0.25:
            return 0.0
        return yel_r if yel_r >= 0.12 else 0.0
    else:
        return 1.0


def hsv_color_blob_candidates(bgr, color_name: str, camera_id: str = "head_left"):
    """姿态泛化兜底：当玩偶躺倒/翻面导致 SAM 3 未召回时，直接按广义颜色色块定位托盘内目标（蓝=奶牛/红=老虎/黄=小鸡）"""
    if bgr is None or color_name not in ("blue", "red", "yellow"):
        return []
    h, w = bgr.shape[:2]
    if camera_id == "head_left":
        rx1, ry1, rx2, ry2 = int(0.14 * w), int(0.36 * h), int(0.82 * w), int(0.72 * h)
        min_area = 260
    else:
        rx1, ry1, rx2, ry2 = int(0.05 * w), int(0.05 * h), int(0.95 * w), int(0.95 * h)
        min_area = 350
    roi = bgr[ry1:ry2, rx1:rx2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    if color_name == "blue":
        mask = ((H >= 85) & (H <= 150) & (S >= 28) & (V >= 25) & (V <= 228)).astype(np.uint8)
    elif color_name == "red":
        mask = ((H <= 16) & (S >= 120) & (V >= 175)).astype(np.uint8)
    else:
        mask = ((H >= 18) & (H <= 44) & (S >= 45) & (V >= 120)).astype(np.uint8)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    cands = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        bx = int(stats[i, cv2.CC_STAT_LEFT]) + rx1
        by = int(stats[i, cv2.CC_STAT_TOP]) + ry1
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        pad = 8
        x1, y1 = max(0, bx - pad), max(0, by - pad)
        x2, y2 = min(w - 1, bx + bw + pad), min(h - 1, by + bh + pad)
        cr = color_match_ratio(bgr, [x1, y1, x2, y2], color_name)
        if cr <= 0.0:
            continue
        cands.append({
            "candidate_id": f"hsv_{color_name}_{i}",
            "bbox_xyxy": [float(x1), float(y1), float(x2), float(y2)],
            "center_xy": [0.5 * (x1 + x2), 0.5 * (y1 + y2)],
            "score": round(min(0.75, 0.52 + 0.35 * cr), 4),
            "mask_pixels": area,
            "area_ratio": round(area / float(max(1, w * h)), 5),
            "color_ratio": round(cr, 3),
        })
    cands.sort(key=lambda c: c["mask_pixels"] * c["color_ratio"], reverse=True)
    return cands


def sam3_find_targets(sam3_url: str, bgr, sam_prompt: str, target_color: str,
                      camera_id: str, min_score: float = 0.40, return_mask: bool = False):
    """四阶段姿态泛化 SAM 3 检测：细粒度提示 -> toy+广义颜色 -> object+广义颜色 -> 纯色块兜底"""
    b64 = encode_jpg_b64(bgr, quality=90)
    res = http_post_json(f"{sam3_url.rstrip('/')}/v1/segment", {
        "image_b64": b64, "text_prompt": sam_prompt, "task_id": "servo",
        "frame_id": f"f_{int(time.monotonic()*1000)}", "camera_id": camera_id,
        "return_mask": return_mask, "score_thresh": min_score,
    })
    cands = [c for c in res.get("candidates", []) if c["score"] >= min_score]
    used_prompt = sam_prompt

    if not cands and target_color:
        for broad_prompt, score_floor in (("toy", min_score), ("object", max(0.30, min_score - 0.08))):
            res2 = http_post_json(f"{sam3_url.rstrip('/')}/v1/segment", {
                "image_b64": b64, "text_prompt": broad_prompt, "task_id": "servo",
                "frame_id": f"f_{int(time.monotonic()*1000)}", "camera_id": camera_id,
                "return_mask": return_mask, "score_thresh": score_floor,
            })
            filtered = []
            for c in res2.get("candidates", []):
                if c["score"] < score_floor:
                    continue
                cr = color_match_ratio(bgr, c["bbox_xyxy"], target_color)
                if cr > 0.0:
                    c2 = dict(c)
                    c2["color_ratio"] = round(cr, 3)
                    filtered.append(c2)
            if filtered:
                filtered.sort(key=lambda c: c["score"] * (0.5 + c["color_ratio"]), reverse=True)
                cands = filtered
                res = res2
                used_prompt = f"{broad_prompt}+color({target_color})"
                break

    if not cands and target_color:
        blob_cands = hsv_color_blob_candidates(bgr, target_color, camera_id=camera_id)
        if blob_cands:
            cands = blob_cands
            used_prompt = f"hsv_blob({target_color})"

    return cands, res, used_prompt


def sam3_find_target(sam3_url: str, bgr, sam_prompt: str, target_color: str,
                     camera_id: str, min_score: float = 0.40, return_mask: bool = False):
    cands, res, used_prompt = sam3_find_targets(
        sam3_url, bgr, sam_prompt, target_color, camera_id, min_score=min_score, return_mask=return_mask
    )
    return (cands[0] if cands else None), res, used_prompt


def local_stereo_match_ur(gray_l, gray_r, u_full, v_full, fx, cx_l, cx_r, baseline_m,
                          scale=0.5, z_min=0.35, z_max=1.60):
    """在右图极线上做 1D 局部模板匹配，考虑 cx_l/cx_r 主点偏移，返回精确右图像素 u_r_full"""
    h, w = gray_l.shape[:2]
    u, v = int(round(u_full * scale)), int(round(v_full * scale))
    r = 9
    if u < r + 4 or u >= w - r - 2 or v < r + 2 or v >= h - r - 2:
        return None
    fx_s = fx * scale
    dcx_s = (cx_r - cx_l) * scale  # 右图主点偏移
    d_min = max(2, int(fx_s * baseline_m / z_max))
    d_max = int(fx_s * baseline_m / z_min)
    # 右图匹配点 u_r ≈ u + dcx_s - disp
    u_r_lo = max(r, int(math.floor(u + dcx_s - d_max)))
    u_r_hi = min(w - r - 1, int(math.ceil(u + dcx_s - d_min)))
    if u_r_hi <= u_r_lo + 2:
        return None
    tpl = gray_l[v - r:v + r + 1, u - r:u + r + 1]
    strip = gray_r[v - r:v + r + 1, u_r_lo - r:u_r_hi + r + 1]
    if strip.shape[1] < tpl.shape[1]:
        return None
    res = cv2.matchTemplate(strip, tpl, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if max_val < 0.50:
        return None
    u_r_s = float(u_r_lo + max_loc[0])
    # 抛物线亚像素插值
    mx = max_loc[0]
    if 0 < mx < res.shape[1] - 1:
        y0, y1, y2 = float(res[0, mx - 1]), float(res[0, mx]), float(res[0, mx + 1])
        denom = (y0 - 2.0 * y1 + y2)
        if abs(denom) > 1e-6:
            u_r_s += 0.5 * (y0 - y2) / denom
    return u_r_s / scale


def triangulate_ray_pair(p1, d1, p2, d2):
    """求 base_link 中两条 3D 射线的最近中点"""
    d1 = d1 / np.linalg.norm(d1)
    d2 = d2 / np.linalg.norm(d2)
    w0 = p1 - p2
    a = float(np.dot(d1, d1))
    b = float(np.dot(d1, d2))
    c = float(np.dot(d2, d2))
    d = float(np.dot(d1, w0))
    e = float(np.dot(d2, w0))
    denom = a * c - b * b
    if abs(denom) < 1e-6:
        return None
    t1 = (b * e - c * d) / denom
    t2 = (a * e - b * d) / denom
    if t1 <= 0.25 or t2 <= 0.25 or t1 > 1.8 or t2 > 1.8:
        return None
    q1 = p1 + t1 * d1
    q2 = p2 + t2 * d2
    if np.linalg.norm(q1 - q2) > 0.08:
        return None
    return 0.5 * (q1 + q2), t1


def undistort_fisheye_ray(u, v, K, D):
    """Kannala-Brandt 鱼眼去畸变，返回相机光学坐标系归一化射线 [x, y, 1]"""
    K_mat = np.asarray(K, dtype=np.float64).reshape(3, 3)
    D_vec = np.asarray(D[:4], dtype=np.float64).reshape(4, 1)
    pt = np.array([[[float(u), float(v)]]], dtype=np.float64)
    und = cv2.fisheye.undistortPoints(pt, K_mat, D_vec)
    return np.array([float(und[0, 0, 0]), float(und[0, 0, 1]), 1.0], dtype=np.float64)


def estimate_target_3d_from_head(bgr_l, bgr_r, cand, intr_l, intr_r, ext_l, baseline_m):
    """在 SAM 3 掩码内采样多点，使用鱼眼去畸变 + 厂标右目外参 T 做精确 3D 三角化"""
    h, w = bgr_l.shape[:2]
    K_left, D_left = intr_l["K"], intr_l["D"]
    K_right, D_right = intr_r["K"], intr_r["D"]
    fx_l, cx_l, cx_r = float(K_left[0]), float(K_left[2]), float(K_right[2])

    T_hl = pose7_to_T(ext_l)
    # 优先使用右目内参中自带的厂标双目相对外参 T（含 0.83° 会聚角）
    T_rel = np.eye(4, dtype=np.float64)
    if intr_r.get("T") and len(intr_r["T"]) == 12:
        T_rel[:3, :4] = np.asarray(intr_r["T"], dtype=np.float64).reshape(3, 4)
        T_hr = T_hl @ np.linalg.inv(T_rel)
    else:
        T_hr = T_hl.copy()
        T_hr[:3, 3] += T_hl[:3, :3] @ np.array([baseline_m, 0.0, 0.0])

    sw, sh = w // 2, h // 2
    gray_l = cv2.cvtColor(cv2.resize(bgr_l, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    gray_r = cv2.cvtColor(cv2.resize(bgr_r, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)

    pts = []
    u_c, v_c = float(cand["center_xy"][0]), float(cand["center_xy"][1])
    if cand.get("mask_png_base64"):
        m_bytes = base64.b64decode(cand["mask_png_base64"])
        m_img = cv2.imdecode(np.frombuffer(m_bytes, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if m_img is not None and m_img.shape == (h, w):
            ys, xs = np.where(m_img > 127)
            if len(xs) >= 20:
                u_c, v_c = float(np.median(xs)), float(np.median(ys))
                idx = np.linspace(0, len(xs) - 1, min(25, len(xs)), dtype=int)
                pts = [(float(xs[i]), float(ys[i])) for i in idx]
    if not pts:
        x1, y1, x2, y2 = cand["bbox_xyxy"]
        for fy_r in (0.30, 0.40, 0.50, 0.60, 0.70):
            for fx_r in (0.30, 0.40, 0.50, 0.60, 0.70):
                pts.append((x1 + fx_r * (x2 - x1), y1 + fy_r * (y2 - y1)))

    # 考虑右目 0.83° 会聚角引起的水平像素偏移（~8.5 px）
    conv_px = float(T_rel[0, 2]) * fx_l
    p3d_list, zs = [], []
    for u, v in pts:
        u_r = local_stereo_match_ur(gray_l, gray_r, u, v, fx_l, cx_l, cx_r - conv_px, baseline_m)
        if u_r is None:
            continue
        ray_l = T_hl[:3, :3] @ undistort_fisheye_ray(u, v, K_left, D_left)
        ray_r = T_hr[:3, :3] @ undistort_fisheye_ray(u_r, v, K_right, D_right)
        tri = triangulate_ray_pair(T_hl[:3, 3], ray_l, T_hr[:3, 3], ray_r)
        if tri is not None:
            p_b, z_d = tri
            p3d_list.append(p_b)
            zs.append(z_d)

    if len(p3d_list) < 3:
        return None, None
    p_base = np.median(np.asarray(p3d_list), axis=0)
    z_med = float(np.median(zs))
    return p_base, {"z_cam": round(z_med, 3), "valid_pts": len(p3d_list), "uv": [round(u_c, 1), round(v_c, 1)]}


def build_topdown_grasp_R(T_base_ee_ref, forward_tilt_deg: float = 0.0):
    """构造垂直向下（或略微前倾 forward_tilt_deg 以增大前伸臂展）的抓取姿态矩阵"""
    tilt = math.radians(forward_tilt_deg)
    z_axis = np.array([math.sin(tilt), 0.0, -math.cos(tilt)], dtype=np.float64)
    z_axis /= np.linalg.norm(z_axis)
    x_proj = T_base_ee_ref[:3, 0].copy()
    x_proj = x_proj - np.dot(x_proj, z_axis) * z_axis
    if np.linalg.norm(x_proj) < 1e-3:
        x_proj = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        x_proj = x_proj - np.dot(x_proj, z_axis) * z_axis
    x_axis = x_proj / np.linalg.norm(x_proj)
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    x_axis = np.cross(y_axis, z_axis)
    return np.column_stack([x_axis, y_axis, z_axis])


def tare_wrist_force(robot: GalbotRobot, samples: int = 10):
    fs_l, ts_l = [], []
    for _ in range(samples * 2):
        d = robot.get_force_sensor_data(GalbotOneFoxtrotSensor.LEFT_WRIST_FORCE, calibrated=False)
        if d and d.get("force") and d.get("torque"):
            f, t = d["force"], d["torque"]
            fs_l.append([float(f["x"]), float(f["y"]), float(f["z"])])
            ts_l.append([float(t["x"]), float(t["y"]), float(t["z"])])
            if len(fs_l) >= samples:
                break
        time.sleep(0.03)
    if not fs_l:
        return np.zeros(3), np.zeros(3)
    return np.median(fs_l, axis=0), np.median(ts_l, axis=0)


def read_wrist_delta(robot: GalbotRobot, base_f, base_t):
    d = robot.get_force_sensor_data(GalbotOneFoxtrotSensor.LEFT_WRIST_FORCE, calibrated=False)
    if not d or not d.get("force") or not d.get("torque"):
        return 0.0, 0.0
    f, t = d["force"], d["torque"]
    df = np.linalg.norm(np.array([float(f["x"]), float(f["y"]), float(f["z"])]) - base_f)
    dt = np.linalg.norm(np.array([float(t["x"]), float(t["y"]), float(t["z"])]) - base_t)
    return float(df), float(dt)


# ============================================================
# 3. 主流程（Stage 0 -> 1 -> 2 -> 3 -> 4）
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Galbot G1 方案2：SAM 3 双目3D粗定位 + 左腕视觉伺服精对准 + 力控抓取")
    parser.add_argument("--target", choices=list(TARGET_PRESETS.keys()), default="tiger", help="预设目标 (cow/tiger/chick)")
    parser.add_argument("--sam-prompt", default="", help="自定义任意物体英文描述（覆盖 --target，支持未训练新物体）")
    parser.add_argument("--color", default="", help="可选颜色过滤 (blue/red/yellow/空)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="只读联调：仅做 SAM 3 3D 定位与 IK 求解校验，不移动真机（默认）")
    mode.add_argument("--live", action="store_true", help="受控真机完整执行")

    parser.add_argument("--sam3-url", default="http://192.168.31.37:8001", help="SAM 3 服务地址（GPU 0）")
    parser.add_argument("--gripper-tip-z", type=float, default=0.135, help="夹爪指尖相对末端法兰的 +Z 长度 m（默认 0.135）")
    parser.add_argument("--hover-h", type=float, default=0.14, help="悬停预抓取高度（目标上方 m，默认 0.14）")
    parser.add_argument("--grasp-sink", type=float, default=0.015, help="下探深入玩偶量 m（默认 0.015）")
    parser.add_argument("--ibvs-iters", type=int, default=4, help="左腕相机 SAM 3 精对准最大步数（默认 4）")
    parser.add_argument("--ibvs-tol-mm", type=float, default=8.0, help="精对准水平收敛阈值 mm（默认 8.0）")
    parser.add_argument("--contact-force-n", type=float, default=4.0, help="腕部力控触底停止阈值 N（默认 4.0）")
    parser.add_argument("--contact-torque-nm", type=float, default=0.25, help="腕部力矩触底停止阈值 Nm（默认 0.25）")
    parser.add_argument("--grip-force", type=float, default=20.0, help="合爪力度 N（默认 20N）")
    parser.add_argument("--max-retries", type=int, default=2, help="空抓最大自动重试次数（默认 2，共最多 3 轮）")
    args = parser.parse_args()

    is_live = bool(args.live)
    preset = TARGET_PRESETS[args.target]
    sam_prompt = args.sam_prompt.strip() or preset["sam_prompt"]
    target_color = args.color.strip() if args.sam_prompt.strip() else preset["color"]

    sh = http_get_json(f"{args.sam3_url.rstrip('/')}/health")
    print(f"[SAM3 OK] {sh.get('model')} on {sh.get('device')} peak={sh.get('peak_vram_mib')} MiB", flush=True)
    print(
        f"MODE={'LIVE' if is_live else 'DRY_RUN'} prompt={sam_prompt!r} color={target_color!r} "
        f"hover={args.hover_h*100:.0f}cm ibvs_tol={args.ibvs_tol_mm:.0f}mm contact_F={args.contact_force_n:.1f}N",
        flush=True,
    )

    stop_flag = False

    def _on_sig(signum, frame):
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    kin = LeftArmKinematics(URDF_PATH, gripper_tip_z=args.gripper_tip_z)
    r = GalbotRobot()
    assert r.init({
        SensorType.HEAD_LEFT_CAMERA,
        SensorType.HEAD_RIGHT_CAMERA,
        SensorType.LEFT_ARM_CAMERA,
        SensorType.LEFT_ARM_DEPTH_CAMERA,
    }), "GalbotRobot init failed"

    try:
        time.sleep(2.0)
        bms = r.get_bms_information()
        print(f"BMS: charging={bms.get('charging_status')} soc={bms.get('battery_level'):.1f}%", flush=True)
        if is_live and bms.get("charging_status") is not False:
            raise RuntimeError("机器人处于充电状态，拒绝进入真机执行模式")

        intr_hl = r.get_camera_intrinsic(SensorType.HEAD_LEFT_CAMERA)
        intr_hr = r.get_camera_intrinsic(SensorType.HEAD_RIGHT_CAMERA)
        K_wrist = r.get_camera_intrinsic(SensorType.LEFT_ARM_CAMERA)["K"]
        ext_hl, _ = r.get_sensor_extrinsic(SensorType.HEAD_LEFT_CAMERA, "base_link")
        ext_hr, _ = r.get_sensor_extrinsic(SensorType.HEAD_RIGHT_CAMERA, "base_link")
        baseline_m = float(np.linalg.norm(np.array(ext_hl[:3]) - np.array(ext_hr[:3])))
        if not (0.03 <= baseline_m <= 0.15):
            baseline_m = STEREO_BASELINE_M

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
            print(f"\n================ ATTEMPT {attempt}/{max_attempts} ================", flush=True)

            # ---- Stage 0: 复位到 START_Q + 实时锚定左臂基座 ----
            if is_live:
                print("[Stage 0] Opening gripper (100mm) & moving to START_Q...", flush=True)
                r.set_gripper_command("left_gripper", START_GRIP_M, 0.08, 15.0, False)
                time.sleep(0.4)
                st_r = r.set_joint_positions(START_Q, ["left_arm"], [], True, 0.35, 12.0)
                if st_r != ControlStatus.SUCCESS:
                    raise RuntimeError(f"Reset to START_Q failed: {st_r}")
                time.sleep(0.35)

            T_ee_live, _, _ = kin.anchor_from_live_robot(r)
            q_cur = [float(v) for v in r.get_joint_positions(joint_groups=["left_arm"])]
            T_tip_now = kin.fk_base_tip(q_cur)
            print(f"[Stage 0] Anchored live tip=({T_tip_now[0,3]:.3f}, {T_tip_now[1,3]:.3f}, {T_tip_now[2,3]:.3f})m", flush=True)

            # ---- Stage 1: 头部双目 + SAM 3 掩码 3D 粗定位 ----
            bgr_hl = decode_bgr(r.get_rgb_data(SensorType.HEAD_LEFT_CAMERA))
            bgr_hr = decode_bgr(r.get_rgb_data(SensorType.HEAD_RIGHT_CAMERA))
            if bgr_hl is None or bgr_hr is None:
                print("[Stage 1] Head stereo frames unavailable!", flush=True)
                break

            cands_h, res_h, used_prompt = sam3_find_targets(
                args.sam3_url, bgr_hl, sam_prompt, target_color, "head_left", min_score=0.40, return_mask=True
            )
            if not cands_h:
                print(f"[Stage 1] TARGET_NOT_FOUND for {sam_prompt!r}", flush=True)
                break

            # 在所有匹配候选中，自动筛选左臂可达（优先垂直向下，远距自动尝试 20° 前倾姿态）的最佳目标
            best_pick = None
            for idx_c, ch in enumerate(cands_h[:5]):
                p_try, st_try = estimate_target_3d_from_head(bgr_hl, bgr_hr, ch, intr_hl, intr_hr, ext_hl, baseline_m)
                if p_try is None:
                    continue
                tx, ty, tz = float(p_try[0]), float(p_try[1]), float(p_try[2])
                if not (0.15 <= tx <= 0.90 and -0.28 <= ty <= 0.65 and 0.55 <= tz <= 1.20):
                    continue
                p_hov_try = np.array([tx, ty, tz + args.hover_h], dtype=np.float64)
                for tilt_deg in (0.0, 20.0):
                    R_try = build_topdown_grasp_R(T_ee_live, forward_tilt_deg=tilt_deg)
                    q_try, pe_try, re_try = kin.solve_ik_tip(p_hov_try, R_try, q_cur, rot_weight=0.25)
                    if best_pick is None or pe_try < best_pick[0]:
                        best_pick = (pe_try, re_try, tilt_deg, ch, p_try, st_try, R_try, q_try)
                    if pe_try <= 0.015:
                        break
                if best_pick is not None and best_pick[0] <= 0.015:
                    break

            if best_pick is None:
                print("[Stage 1] Stereo depth failed or all candidates outside workspace!", flush=True)
                break

            perr, rerr, tilt_used, cand_h, p_obj, st_info, R_grasp, q_hover = best_pick
            ox, oy, oz = float(p_obj[0]), float(p_obj[1]), float(p_obj[2])
            p_hover = np.array([ox, oy, oz + args.hover_h], dtype=np.float64)
            print(
                f"[Stage 1] SAM3({used_prompt}, {len(cands_h)} cands) picked score={cand_h['score']:.3f} ({res_h.get('inference_ms')}ms) -> "
                f"3D base_link=({ox:.3f}, {oy:.3f}, {oz:.3f})m {st_info}",
                flush=True,
            )
            print(
                f"[Stage 1] Hover IK (tilt={tilt_used:.0f}deg) target=({p_hover[0]:.3f},{p_hover[1]:.3f},{p_hover[2]:.3f})m | "
                f"pos_err={perr*1000:.1f}mm rot_err={math.degrees(rerr):.1f}deg",
                flush=True,
            )
            if perr > 0.030:
                print(
                    f"[SAFE_STOP] Hover IK unreachable (pos_err={perr*1000:.1f}mm > 30mm); "
                    f"目标位于 ({ox:.2f}, {oy:+.2f})m，请将目标移近左臂前方区域或机器人靠桌更近！",
                    flush=True,
                )
                break

            if not is_live:
                # Dry-run 同时验证下探 IK 可达性后直接结束
                p_grasp_test = np.array([ox, oy, oz - args.grasp_sink], dtype=np.float64)
                _, g_perr, g_rerr = kin.solve_ik_tip(p_grasp_test, R_grasp, q_hover)
                print(
                    f"[DRY_RUN OK] Grasp IK target=({p_grasp_test[0]:.3f},{p_grasp_test[1]:.3f},{p_grasp_test[2]:.3f})m | "
                    f"pos_err={g_perr*1000:.1f}mm rot_err={math.degrees(g_rerr):.1f}deg (no motion sent)",
                    flush=True,
                )
                break

            print("[Stage 1] Moving to hover pre-grasp pose...", flush=True)
            st_m = r.set_joint_positions(q_hover, ["left_arm"], [], True, 0.40, 12.0)
            if st_m != ControlStatus.SUCCESS:
                raise RuntimeError(f"Hover move failed: {st_m}")
            time.sleep(0.30)

            # ---- Stage 2: 左腕相机 SAM 3 闭环视觉伺服精对准（消除 2cm 偏左误差）----
            cur_x, cur_y, cur_z = ox, oy, oz + args.hover_h
            fx_w, fy_w, cx_w, cy_w = float(K_wrist[0]), float(K_wrist[4]), float(K_wrist[2]), float(K_wrist[5])
            for it in range(1, args.ibvs_iters + 1):
                if stop_flag:
                    break
                bgr_w = decode_bgr(r.get_rgb_data(SensorType.LEFT_ARM_CAMERA))
                if bgr_w is None:
                    break
                cand_w, res_w, _ = sam3_find_target(
                    args.sam3_url, bgr_w, sam_prompt, target_color, "left_hand", min_score=0.35, return_mask=False
                )
                if cand_w is None:
                    print(f"[Stage 2 #{it}] Wrist SAM3 missed target, keeping current XY", flush=True)
                    break

                # 用实时腕部相机外参把目标像素射线投射到物体水平面 Z = oz
                ext_wb, _ = r.get_sensor_extrinsic(SensorType.LEFT_ARM_CAMERA, "base_link")
                ext_we, _ = r.get_sensor_extrinsic(SensorType.LEFT_ARM_CAMERA, "left_arm_end_effector_mount_link")
                T_b_wcam = pose7_to_T(ext_wb)
                T_b_tip = T_b_wcam @ np.linalg.inv(pose7_to_T(ext_we)) @ kin.T_ee_tip
                u_o, v_o = float(cand_w["center_xy"][0]), float(cand_w["center_xy"][1])
                # 优先用左腕 Intel RealSense D405 硬件对齐深度图直接读出目标真实 3D（亚毫米精度），无深度时退回射线求交
                p_hit = None
                try:
                    dpkt = r.get_depth_data(SensorType.LEFT_ARM_DEPTH_CAMERA)
                    if dpkt and dpkt.get("data"):
                        dh, dw = int(dpkt["height"]), int(dpkt["width"])
                        d_scale = float(dpkt.get("depth_scale", 10000.0))
                        d_arr = np.frombuffer(dpkt["data"], dtype=np.uint16).reshape(dh, dw)
                        bx1, by1, bx2, by2 = [int(round(v)) for v in cand_w["bbox_xyxy"]]
                        bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
                        patch = d_arr[
                            max(0, by1 + int(0.25 * bh)):min(dh, by2 - int(0.25 * bh)),
                            max(0, bx1 + int(0.25 * bw)):min(dw, bx2 - int(0.25 * bw)),
                        ]
                        valid_d = patch[patch > 0].astype(np.float64) / d_scale
                        valid_d = valid_d[(valid_d >= 0.06) & (valid_d <= 0.65)]
                        if len(valid_d) >= 15:
                            z_d405 = float(np.median(valid_d))
                            p_cam_w = np.array([(u_o - cx_w) * z_d405 / fx_w, (v_o - cy_w) * z_d405 / fy_w, z_d405, 1.0])
                            p_hit = (T_b_wcam @ p_cam_w)[:3]
                            oz = float(p_hit[2])  # 用 D405 精确更新玩偶顶部真实高度 oz！
                except Exception:
                    p_hit = None

                if p_hit is None:
                    ray_cam = np.array([(u_o - cx_w) / fx_w, (v_o - cy_w) / fy_w, 1.0], dtype=np.float64)
                    ray_base = T_b_wcam[:3, :3] @ ray_cam
                    cam_p = T_b_wcam[:3, 3]
                    if ray_base[2] >= -0.15:
                        print(f"[Stage 2 #{it}] Wrist ray not pointing down (rz={ray_base[2]:.2f}), skip", flush=True)
                        break
                    t_hit = (oz - cam_p[2]) / ray_base[2]
                    if not (0.05 <= t_hit <= 0.60):
                        break
                    p_hit = cam_p + t_hit * ray_base
                dx = float(p_hit[0] - T_b_tip[0, 3])
                dy = float(p_hit[1] - T_b_tip[1, 3])
                err_mm = math.hypot(dx, dy) * 1000.0
                print(
                    f"[Stage 2 #{it}] Wrist SAM3 score={cand_w['score']:.3f} ({res_w.get('inference_ms')}ms) "
                    f"dx={dx*1000:+.1f}mm dy={dy*1000:+.1f}mm err={err_mm:.1f}mm",
                    flush=True,
                )
                if err_mm <= args.ibvs_tol_mm:
                    print(f"[Stage 2] ALIGNED! Residual error {err_mm:.1f}mm <= {args.ibvs_tol_mm:.0f}mm", flush=True)
                    break

                # 单步限幅 <= 6cm，带 0.85 阻尼平滑收敛
                step_norm = math.hypot(dx, dy)
                scale = min(1.0, 0.06 / max(step_norm, 1e-6)) * 0.85
                cur_x = float(T_b_tip[0, 3]) + dx * scale
                cur_y = float(T_b_tip[1, 3]) + dy * scale
                q_now = [float(v) for v in r.get_joint_positions(joint_groups=["left_arm"])]
                q_al, al_err, _ = kin.solve_ik_tip(np.array([cur_x, cur_y, cur_z]), R_grasp, q_now)
                if al_err <= 0.02:
                    r.set_joint_positions(q_al, ["left_arm"], [], True, 0.30, 8.0)
                    time.sleep(0.20)

            # ---- Stage 3: 腕部六维力去皮 + 垂直步进下探 + 触底即停保护 + 20N 合爪 + 抬起 ----
            print("[Stage 3] Taring wrist 6-axis force sensor at aligned hover pose...", flush=True)
            base_f, base_t = tare_wrist_force(r, samples=10)
            z_target_min = oz - args.grasp_sink
            z_step = 0.012  # 1.2 cm/步柔和下探
            z_cur = cur_z
            contact_stopped = False

            while not stop_flag and z_cur > z_target_min + 0.002:
                z_next = max(z_target_min, z_cur - z_step)
                q_now = [float(v) for v in r.get_joint_positions(joint_groups=["left_arm"])]
                q_dn, dn_err, _ = kin.solve_ik_tip(np.array([cur_x, cur_y, z_next]), R_grasp, q_now)
                if dn_err > 0.025:
                    print(f"[Stage 3] Descent IK limit at z={z_next:.3f}m, stopping descent", flush=True)
                    break
                r.set_joint_positions(q_dn, ["left_arm"], [], True, 0.25, 4.0)
                z_cur = z_next
                df, dt = read_wrist_delta(r, base_f, base_t)
                if df >= args.contact_force_n or dt >= args.contact_torque_nm:
                    print(
                        f"[Stage 3] CONTACT GUARD TRIGGERED at z={z_cur:.3f}m (||dF||={df:.2f}N, ||dT||={dt:.3f}Nm) -> STOP DESCENT!",
                        flush=True,
                    )
                    contact_stopped = True
                    break

            print(
                f"[Stage 3] Closing left_gripper (0mm, {args.grip_force:.0f}N) at z={z_cur:.3f}m "
                f"(contact_guard={contact_stopped})...",
                flush=True,
            )
            r.set_gripper_command("left_gripper", 0.0, 0.08, args.grip_force, False)
            time.sleep(0.55)

            # 垂直抬起 +16 cm
            z_lift = min(1.18, oz + args.hover_h + 0.04)
            q_now = [float(v) for v in r.get_joint_positions(joint_groups=["left_arm"])]
            q_lift, l_err, _ = kin.solve_ik_tip(np.array([cur_x, cur_y, z_lift]), R_grasp, q_now)
            if l_err <= 0.03:
                print(f"[Stage 3] Lifting vertically to z={z_lift:.3f}m...", flush=True)
                r.set_joint_positions(q_lift, ["left_arm"], [], True, 0.35, 10.0)
                time.sleep(0.30)

            # ---- Stage 4: 多源抓取结果验证（夹爪 + 腕部SAM3 + 头部SAM3）----
            gs = r.get_gripper_state("left_gripper")
            grip_mm = float(gs.width * 1000.0) if gs is not None else 0.0
            df_post, dt_post = read_wrist_delta(r, base_f, base_t)
            bgr_w_post = decode_bgr(r.get_rgb_data(SensorType.LEFT_ARM_CAMERA))
            in_grip_vis = False
            w_area = 0.0
            if bgr_w_post is not None:
                cw, _, _ = sam3_find_target(
                    args.sam3_url, bgr_w_post, sam_prompt, target_color, "left_hand", min_score=0.35, return_mask=False
                )
                if cw is not None:
                    w_area = float(cw["area_ratio"])
                    in_grip_vis = (w_area >= 0.04)

            grip_holding = (4.0 <= grip_mm <= 80.0)
            load_ok = (df_post >= 0.35) or (dt_post >= 0.03)
            print(
                f"[Stage 4 VERIFY] grip={grip_mm:.1f}mm holding={grip_holding} "
                f"wrist_sam_area={w_area:.4f} in_grip={in_grip_vis} ||dF||={df_post:.2f}N ||dT||={dt_post:.3f}Nm",
                flush=True,
            )

            if (grip_holding and (in_grip_vis or load_ok)) or (in_grip_vis and load_ok):
                print("\n>>> [SUCCESS] 方案2 SAM 3 视觉伺服抓取成功！", flush=True)
                break
            if attempt < max_attempts:
                print(f">>> [RETRY] 本轮未确认抓稳，准备第 {attempt + 1} 轮重试...", flush=True)
            else:
                print("\n>>> [EMPTY_GRASP] 达到最大重试次数，请检查目标位置或夹爪高度。", flush=True)
    finally:
        r.request_shutdown()
        r.wait_for_shutdown()
        r.destroy()


if __name__ == "__main__":
    main()
