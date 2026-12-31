#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Galbot G1 视觉标定相对位姿抓取三合一脚本（蓝色小牛 / 红色小虎 / 黄色小鸡）
完整整合三套已实机验证的 Calibrated Relative Pose 策略：
  1. 蓝色小牛 (cow)   : 示教偏移 (-2.38cm, +5.08cm)，左侧工作空间 y<=0.62m，第二排(x>=0.55m)前伸+3cm
  2. 红色小虎 (tiger) : 示教偏移 (-3.75cm, +3.02cm，含偏右2cm微调)，第二排(x>=0.53m)前伸+3cm
  3. 黄色小鸡 (chick) : 右侧托盘抗蓝蛋壳识别 + 三姿态自适应 (STAND / SUPINE / LYING_SIDE)
                        + 防碰机身绕行路线 (先左肩正前方 y>=0.22m 前伸再右移) + 第二排(x>=0.62m)前伸+3cm
  4. 通用核心机制     : +14cm 高空伸爪、后两排优先从左到右、22N合爪+1.40s停稳+4cm微抬
                        + 三路 OR 夹取成功识别 (宽度/力度/左腕视觉满足其一即不松爪)
                        + 四段防划托盘安全回 START_Q 并保持闭合 + 空抓自动重试
"""

import argparse
import base64
import inspect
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
    sam3_find_targets,
)
from pi05_sam3_hybrid_grasp import (
    safe_lift_retreat_and_return,
    verify_grasp_3way,
    wait_gripper_settled,
)


# 右臂初始基准位姿（与 restore_pose 保持一致）
RIGHT_START_Q = [-2.7233, 1.5226, 0.5798, 2.0974, 0.0726, 0.7408, -0.0432]

_RIGHT_KIN_CLS = None


# 右臂 7 轴关节安全限位（精确取自 URDF right_arm_joint1..7）
RIGHT_ARM_LIMITS = [
    (-3.004, 3.004),
    (-1.608, 1.608),
    (-2.917, 2.917),
    (0.300, 2.568),
    (-2.917, 2.917),
    (-0.735, 0.822),
    (-1.538, 1.538),
]


def get_right_arm_kinematics_class():
    """基于 LeftArmKinematics 动态镜像生成 RightArmKinematics（复用同一套 URDF 解析与 IK 求解器）"""
    global _RIGHT_KIN_CLS
    if _RIGHT_KIN_CLS is None:
        src = inspect.getsource(LeftArmKinematics)
        r_src = (
            src.replace("class LeftArmKinematics", "class RightArmKinematics")
            .replace("left_arm", "right_arm")
            .replace("LEFT_ARM", "RIGHT_ARM")
        )
        ns = dict(inspect.getmodule(LeftArmKinematics).__dict__)
        ns["RIGHT_ARM_LIMITS"] = RIGHT_ARM_LIMITS
        exec(r_src, ns)
        _RIGHT_KIN_CLS = ns["RightArmKinematics"]
    return _RIGHT_KIN_CLS


# ============================================================
# 三类玩偶实机标定参数汇总（新 A 点：对准中间托盘正中，左右对称）
# ============================================================

TOY_PROFILES = {
    "cow": {
        "cn_name": "蓝色小牛",
        "arm": "left",
        "color": "blue",
        "sam_prompt": "blue cow plush toy",
        "use_tray_zone_only": False,
        "u_range": (260.0, 640.0),  # 放宽像素范围兼容 A 点停靠微小偏航（已有蓝色 HSV 过滤，绝不会误选红虎）
        "v_range": (380.0, 740.0),
        "ws_x": (0.32, 0.78),
        "ws_y": (0.05, 0.36),  # 收紧左侧上限至 +0.36m，彻底避开左侧展柜立柱/玻璃边框
        "near_2_rows_x": 0.66,
        "row2_x_thresh": 0.55,
        "ik_err_max": 0.018,
        "anti_torso_left_entry": True,  # 先沿左肩安全通道(y<=+0.26m)高空直入，绝不向左侧大跨度横甩撞柜！
        "poses": {
            "DEFAULT": {
                # 2026-12-29 新A点前排靠右蓝色小牛实机重新标定（tip_base=[0.5138, 0.2207, 0.9735], cow_xy=[0.5163, 0.1643]）
                "q": [1.36457, -1.53146, -0.53809, -1.71923, -0.12677, 0.25888, 0.03034],
                "rel_xy": (-0.0025, 0.0564),
                "z_adj": 0.0,
            },
            "ROW2_LEFT": {
                # 2026-12-29 新A点第二排靠左蓝色小牛实机标定（tip_base=[0.6362, 0.3346, 1.0016], cow_xy=[0.5796, 0.2918]）
                "q": [0.99426, -1.48544, -0.80275, -1.42871, 0.15155, 0.29153, 0.02986],
                "rel_xy": (0.0566, 0.0428),
                "z_adj": 0.0,
            },
        },
    },
    "tiger": {
        "cn_name": "红色小虎(左臂)",
        "arm": "left",
        "color": "red",
        "sam_prompt": "red tiger plush toy",
        "use_tray_zone_only": False,
        "u_range": (530.0, 810.0),
        "v_range": (380.0, 740.0),
        "ws_x": (0.30, 0.78),
        "ws_y": (-0.22, 0.30),
        "near_2_rows_x": 0.64,
        "row2_x_thresh": 0.53,
        "ik_err_max": 0.018,
        "anti_torso_left_entry": True,  # 先沿左肩正前方 y>=+0.22m 高位前伸再横移，消除斜甩腰部冲击力矩与蹭柜风险
        "poses": {
            "DEFAULT": {
                # 2026-12-29 新A点第一排左侧红色小老虎左臂大余量防限位实机标定（tip_base=[0.5593, 0.0231, 0.9944], tiger_xy=[0.5084, -0.0223]）
                "q": [1.08126, -1.33938, -0.08602, -1.68414, -0.17046, 0.51429, 0.25416],
                "rel_xy": (0.0509, 0.0454),
                "z_adj": 0.0,
            },
            "BOTTOM_RIGHT": {
                # 2026-12-29 实机示教右下角红色小老虎防限位姿态
                "q": [1.40326, -1.5196, -0.53668, -1.62815, -0.10525, -0.00652, 0.38215],
                "rel_xy": (-0.0328, 0.0923),
                "z_adj": 0.0,
            },
            "ROW2_LEFT": {
                # 2026-12-29 新A点第二排最左侧红色小老虎左臂实机标定（tip_base=[0.5857, 0.0833, 0.9809], tiger_xy=[0.5718, 0.0672]）
                "q": [1.09486, -1.53532, -0.32089, -1.49156, 0.0721, 0.2956, -0.01098],
                "rel_xy": (0.0139, 0.0161),
                "z_adj": 0.0,
            },
            "ROW2_MID": {
                # 2026-12-29 新A点第二排中间红色小老虎左臂实机标定（tip_base=[0.5840, 0.0053, 0.9803], tiger_xy=[0.5685, 0.0084]）
                "q": [1.02916, -1.53463, -0.17296, -1.42945, 0.07011, 0.29323, -0.01079],
                "rel_xy": (0.0154, -0.0030),
                "z_adj": 0.0,
            },
        },
    },
    "tiger_right": {
        "cn_name": "红色小虎(右臂)",
        "arm": "right",
        "color": "red",
        "sam_prompt": "red tiger plush toy",
        "use_tray_zone_only": False,
        "u_range": (530.0, 810.0),
        "v_range": (380.0, 740.0),
        "ws_x": (0.32, 0.74),  # 兼容 rel_x=+5.2cm 后的前排+中排红虎（0.68~0.73m），同时拦住过远后排防限位
        "ws_y": (-0.34, 0.18),
        "near_2_rows_x": 0.68,
        "row2_x_thresh": 0.63,
        "ik_err_max": 0.022,
        "anti_torso_left_entry": True,  # 右臂镜像：先沿右肩正前方 y<=-0.22m 高位前伸再左移
        "poses": {
            "DEFAULT": {
                # 2026-12-29 新 A 点第一排右侧红虎右臂大余量防限位实机标定 (uv=(757.7,592.9), xy=(0.5010,-0.0943), tip=(0.5529,-0.1405,0.9927))
                "q": [-1.15739, 1.28895, 0.21895, 1.73692, 0.07564, -0.61362, -0.04794],
                "rel_xy": (0.0519, -0.0463),
                "z_adj": 0.0,
            }
        },
    },
    "chick": {
        "cn_name": "黄色小鸡(右臂)",
        "arm": "right",
        "color": "yellow",
        "sam_prompt": "yellow chick plush toy",
        "use_tray_zone_only": True,  # 右侧托盘分区抗蓝蛋壳误判 + HSV 防红虎串色
        "u_range": (710.0, 980.0),
        "v_range": (380.0, 740.0),
        "ws_x": (0.35, 0.67),  # 仅抓前排+中排，不抓后排
        "ws_y": (-0.42, 0.05),
        "near_2_rows_x": 0.67,
        "row2_x_thresh": 0.57,  # 中排黄色小鸡额外前伸 +2cm 确保指尖对准主体中心
        "ik_err_max": 0.022,
        "anti_torso_left_entry": True,  # 右臂镜像：先沿右肩正前方 y<=-0.22m 高位前伸再平移
        "poses": {
            "STAND": {
                # 2026-12-29 实机示教右手站姿中排靠左 (tip=(0.6351,-0.0706,0.9872))，下探 -2.5cm 确保包住顺滑小鸡身体
                "q": [-0.90464, 1.50632, 0.1986, 1.31433, 0.03444, -0.14245, -0.06366],
                "rel_xy": (0.0048, -0.0566),
                "z_adj": -0.025,
            },
            "SUPINE": {
                # 2026-12-29 实机示教右手仰卧/躺姿中排靠左 (tip=(0.5991,-0.0826,0.9729), ar=1.23)，下探 -2.2cm
                "q": [-1.00514, 1.50464, 0.22307, 1.37378, 0.00029, -0.1655, -0.06445],
                "rel_xy": (0.0044, -0.0599),
                "z_adj": -0.022,
            },
            "LYING_SIDE": {
                # 2026-12-29 实机示教右手侧卧中排靠左 (tip=(0.6080,-0.0712,0.9919), ar=1.10)，下探 -2.5cm
                "q": [-0.91094, 1.53374, 0.20265, 1.26642, 0.0007, -0.1406, -0.17205],
                "rel_xy": (0.0332, -0.0664),
                "z_adj": -0.025,
            },
            "FRONT_ROW": {
                # 2026-12-29 第一排黄色小鸡右臂防限位姿态；rel_xy 对齐无遮挡标定基准 (-0.058m Y 偏移)，杜绝因示教时右臂遮挡像素导致抓到两托盘中间隔板！
                "q": [-1.15614, 1.42687, 0.50535, 1.6271, 0.18662, -0.62172, -0.04547],
                "rel_xy": (0.0150, -0.0580),
                "z_adj": 0.0,
            },
        },
    },
}

SUPINE_ASPECT_MIN = 0.83
SIDE_LYING_ASPECT_MIN = 1.07


def _bbox_color_ratios(bgr, bbox_xyxy):
    """计算候选框中心 70% 区域内红(老虎)/黄(小鸡)/蓝(小牛)像素占比，杜绝跨托盘抓错玩偶"""
    h_img, w_img = bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    mx, my = (x2 - x1) * 0.15, (y2 - y1) * 0.15
    ix1 = max(0, int(round(x1 + mx)))
    iy1 = max(0, int(round(y1 + my)))
    ix2 = min(w_img, int(round(x2 - mx)))
    iy2 = min(h_img, int(round(y2 - my)))
    if ix2 <= ix1 + 4 or iy2 <= iy1 + 4:
        return 0.0, 0.0, 0.0
    crop = bgr[iy1:iy2, ix1:ix2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    total = float(H.size)
    # 红色小老虎（鲜红/橘红，排除肤色与暖黄）
    red_mask = ((H <= 11) | (H >= 166)) & (S >= 85) & (V >= 55)
    # 黄色小鸡（明黄/浅黄/奶油黄，兼容带蓝蛋壳的小鸡身体）
    yellow_mask = (H >= 14) & (H <= 38) & (S >= 42) & (V >= 90)
    # 蓝色小牛（深蓝/牛仔蓝）
    blue_mask = (H >= 96) & (H <= 132) & (S >= 65) & (V >= 45)
    return float(np.count_nonzero(red_mask)) / total, float(np.count_nonzero(yellow_mask)) / total, float(np.count_nonzero(blue_mask)) / total


def detect_zone_toys(sam3_url: str, bgr, u_range, v_range, min_score: float = 0.35, target_color: str = "yellow"):
    """SAM 3 通用 toy/plush toy/object 检测 + 指定托盘分区 + HSV 防串色校验（彻底杜绝把红色小老虎误抓成黄色小鸡）"""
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
                "task_id": "calib_grasp",
                "frame_id": f"g_{int(time.monotonic()*1000)}",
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
            if u_range[0] <= u <= u_range[1] and v_range[0] <= v <= v_range[1]:
                x1, y1, x2, y2 = c["bbox_xyxy"]
                bw, bh = x2 - x1, y2 - y1
                if 35 <= bw <= 220 and 35 <= bh <= 220:
                    r_rat, y_rat, b_rat = _bbox_color_ratios(bgr, c["bbox_xyxy"])
                    if target_color == "yellow":
                        # 严禁抓红色小老虎（red_ratio >= 0.14 直接剔除），且必须含一定黄色/暖黄小鸡身体像素
                        if r_rat >= 0.14 or y_rat < 0.06:
                            print(
                                f"  [COLOR_GUARD] skip non-chick at uv=({u:.1f},{v:.1f}) "
                                f"red={r_rat:.2f} yellow={y_rat:.2f} blue={b_rat:.2f}",
                                flush=True,
                            )
                            continue
                    elif target_color == "red":
                        if r_rat < 0.12:
                            continue
                    elif target_color == "blue":
                        if r_rat >= 0.14 or b_rat < 0.06:
                            continue
                    hits.append(c)
        if hits:
            return hits, f"{prompt}+tray_zone+color({target_color})"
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


def pick_pose_key(task: str, bbox_xyxy) -> tuple:
    x1, y1, x2, y2 = bbox_xyxy
    ar = float(x2 - x1) / max(1.0, float(y2 - y1))
    u = 0.5 * (float(x1) + float(x2))
    v = 0.5 * (float(y1) + float(y2))
    if task == "cow":
        # 新 A 点第二排及后排靠左蓝色小牛启用专用示教姿态 ROW2_LEFT
        if u <= 475.0 and v <= 565.0:
            return "ROW2_LEFT", ar
        return "DEFAULT", ar
    if task == "tiger":
        # 新 A 点前排红虎（左臂）统一采用最新大余量防限位示教姿态 DEFAULT（不再落入旧 BOTTOM_RIGHT）
        if v >= 565.0:
            return "DEFAULT", ar
        # 新 A 点第二排及后排红虎（左臂）：最左侧 u<680 用 ROW2_LEFT，中间及右侧 u>=680 用 ROW2_MID
        return ("ROW2_LEFT" if u < 680.0 else "ROW2_MID"), ar
    if task != "chick":
        return "DEFAULT", ar
    # 第一排黄色小鸡（v>=540）优先采用实机标定的防限位前排姿态 FRONT_ROW
    if v >= 540.0:
        return "FRONT_ROW", ar
    # 中排黄色小鸡三姿态判别：ar>=1.16 仰卧(SUPINE, 实测1.23)，1.00<=ar<1.16 侧卧(LYING_SIDE, 实测1.10)，否则站姿(STAND)
    if ar >= 1.16:
        return "SUPINE", ar
    if ar >= 1.00:
        return "LYING_SIDE", ar
    return "STAND", ar


def wait_gripper_settled_arm(robot: GalbotRobot, gripper_name: str, min_wait_s: float = 0.90, max_wait_s: float = 1.25) -> float:
    if gripper_name == "left_gripper":
        return wait_gripper_settled(robot, min_wait_s=min_wait_s, max_wait_s=max_wait_s)
    t0 = time.monotonic()
    last_w = -1.0
    while True:
        time.sleep(0.10)
        gs = robot.get_gripper_state(gripper_name)
        w = float(gs.width) * 1000.0 if gs is not None else -1.0
        elapsed = time.monotonic() - t0
        if elapsed >= min_wait_s and abs(w - last_w) < 0.8:
            return w
        if elapsed >= max_wait_s:
            return w
        last_w = w


def verify_grasp_3way_arm(robot: GalbotRobot, arm: str, target_color: str, min_width_mm: float = 3.5, max_width_mm: float = 86.0):
    if arm == "left":
        return verify_grasp_3way(robot, target_color=target_color, min_width_mm=min_width_mm, max_width_mm=max_width_mm)
    # 右臂严格对齐左臂三路 OR 校验（夹爪宽度 / 受力且非0mm死点 / 右腕 D405 深度<=16.5cm + RGB 颜色/蛋壳）
    gs = robot.get_gripper_state("right_gripper")
    width_mm = round(float(gs.width) * 1000.0, 1) if gs is not None else 0.0
    effort = round(abs(float(getattr(gs, "effort", 0.0))), 2) if gs is not None else 0.0
    width_ok = bool(min_width_mm <= width_mm <= max_width_mm)
    # 关键：必须 width_mm >= 1.5mm，彻底排除空抓闭合到 0mm 机械死点时的堵转力矩假阳性！
    effort_ok = bool(effort >= 1.5 and width_mm >= 1.5)

    z_d405 = 9.99
    color_r = 0.0
    vision_ok = False
    try:
        dpkt = robot.get_depth_data(SensorType.RIGHT_ARM_DEPTH_CAMERA)
        if dpkt and dpkt.get("data"):
            dh, dw = int(dpkt["height"]), int(dpkt["width"])
            scale = float(dpkt.get("depth_scale", 10000.0))
            d_img = np.frombuffer(dpkt["data"], dtype=np.uint16).reshape((dh, dw)).astype(np.float32) / scale
            patch = d_img[int(0.32 * dh):int(0.86 * dh), int(0.24 * dw):int(0.76 * dw)]
            valid = patch[(patch > 0.045) & (patch < 0.80)]
            if valid.size >= 35:
                z_d405 = float(np.percentile(valid, 25))
        bgr_w = decode_bgr(robot.get_rgb_data(SensorType.RIGHT_ARM_CAMERA))
        if bgr_w is not None and bgr_w.size > 0:
            h, w = bgr_w.shape[:2]
            r_rat, y_rat, b_rat = _bbox_color_ratios(bgr_w, [w * 0.20, h * 0.28, w * 0.80, h * 0.88])
            color_r = round({"red": r_rat, "yellow": y_rat, "blue": b_rat}.get(target_color, 0.0), 3)
            if target_color == "yellow" and color_r < 0.04:
                # 兼容小鸡浅蓝蛋壳朝向相机的情况
                crop = bgr_w[int(0.28 * h):int(0.88 * h), int(0.20 * w):int(0.80 * w)]
                hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
                shell_r = float(((H >= 80) & (H <= 135) & (S >= 18) & (V >= 150)).mean())
                if shell_r >= 0.06:
                    color_r = round(shell_r, 3)
        # 必须有右腕 D405 近距深度确认（<=16.5cm），防止看到下方托盘玩偶误判成功！
        if (0.045 <= z_d405 <= 0.165) and (not target_color or color_r >= 0.04):
            vision_ok = True
    except Exception:
        pass
    grasped = bool(width_ok or effort_ok or vision_ok)
    return grasped, {
        "width_mm": width_mm, "width_ok": width_ok,
        "effort": effort, "effort_ok": effort_ok,
        "z_d405_cm": round(z_d405 * 100.0, 1) if z_d405 < 5.0 else -1.0,
        "color_r": color_r, "vision_ok": vision_ok,
    }


def safe_lift_retreat_and_return_arm(
    robot: GalbotRobot,
    kin,
    arm: str,
    *,
    lift_m: float = 0.08,
    collinear_y_m: float = 0.22,
    post_collinear_lift_m: float = 0.12,
    open_gripper_after_lift: bool = False,
):
    if arm == "left":
        return safe_lift_retreat_and_return(
            robot, kin, lift_m=lift_m, collinear_y_m=collinear_y_m,
            post_collinear_lift_m=post_collinear_lift_m, open_gripper_after_lift=open_gripper_after_lift,
        )
    # 右臂四段安全高抬撤回：垂直抬升 -> 右移至右肩正前方 y<=-0.22m -> 高空再抬 -> 回 RIGHT_START_Q
    q_cur = [float(v) for v in robot.get_joint_positions(joint_groups=["right_arm"])]
    T_now = kin.fk_base_tip(q_cur)
    p = T_now[:3, 3].copy()
    R = T_now[:3, :3].copy()
    # 1. 垂直抬升
    p1 = p.copy()
    p1[2] = min(1.22, p[2] + lift_m)
    q1, e1, _ = kin.solve_ik_tip(p1, R, q_cur, max_iter=80, rot_weight=0.12)
    if e1 <= 0.028:
        print(f"  [RIGHT RETREAT 1/4] Vertical lift (+{lift_m*100:.1f}cm) -> z={p1[2]:.3f}m (ik={e1*1000:.1f}mm)", flush=True)
        robot.set_joint_positions(q1, ["right_arm"], [], True, 0.48, 8.0)
        q_cur = q1
        p = p1
    if open_gripper_after_lift:
        robot.set_gripper_command("right_gripper", START_GRIP_M, 0.08, 15.0, False)
        time.sleep(0.35)
    # 2. 向右移至右肩共线 y <= -collinear_y_m
    target_y = -abs(collinear_y_m)
    if p[1] > target_y + 0.03:
        p2 = p.copy()
        p2[1] = target_y
        q2, e2, _ = kin.solve_ik_tip(p2, R, q_cur, max_iter=80, rot_weight=0.06)
        if e2 <= 0.030:
            print(f"  [RIGHT RETREAT 2/4] Shift RIGHT to y={p2[1]:.3f}m (ik={e2*1000:.1f}mm)", flush=True)
            robot.set_joint_positions(q2, ["right_arm"], [], True, 0.52, 8.0)
            q_cur = q2
            p = p2
    # 3. 高空再抬
    p3 = p.copy()
    p3[2] = min(1.26, p[2] + post_collinear_lift_m)
    q3, e3, _ = kin.solve_ik_tip(p3, R, q_cur, max_iter=80, rot_weight=0.05)
    if e3 <= 0.032:
        print(f"  [RIGHT RETREAT 3/4] High clearance lift -> z={p3[2]:.3f}m (ik={e3*1000:.1f}mm)", flush=True)
        robot.set_joint_positions(q3, ["right_arm"], [], True, 0.55, 8.0)
    # 4. 回到 RIGHT_START_Q
    print("  [RIGHT RETREAT 4/4] Returning to RIGHT_START_Q (0.60 rad/s)...", flush=True)
    return robot.set_joint_positions(RIGHT_START_Q, ["right_arm"], [], True, 0.60, 12.0)


def run_calibrated_grasp(
    robot: GalbotRobot,
    task: str,
    *,
    arm: str = None,
    is_live: bool = True,
    sam3_url: str = "http://192.168.31.37:8001",
    hover_cm: float = 14.0,
    z_offset_cm: float = 0.0,
    row2_extra_x_cm: float = 3.0,
    speed: float = 0.70,
    descend_speed: float = 0.40,
    grip_force: float = 28.0,
    grip_settle_s: float = 1.05,
    max_retries: int = 2,
    no_reset: bool = False,
    stop_flag_fn=None,
) -> bool:
    """复用已有 GalbotRobot 实例执行左/右臂视觉标定相对位姿抓取（供单进程全流程与独立脚本共用）"""
    if stop_flag_fn is None:
        stop_flag_fn = lambda: False

    # 若外部指定 arm="right" 抓 tiger，自动路由至 tiger_right 配置
    prof_key = "tiger_right" if (task == "tiger" and arm == "right") else task
    prof = TOY_PROFILES[prof_key]
    use_arm = arm or prof.get("arm", "left")
    arm_group = "right_arm" if use_arm == "right" else "left_arm"
    grip_name = "right_gripper" if use_arm == "right" else "left_gripper"
    arm_start_q = RIGHT_START_Q if use_arm == "right" else START_Q

    sh = http_get_json(f"{sam3_url.rstrip('/')}/health", timeout=4.0)
    print(f"[SAM3 OK] {sh.get('model')} on {sh.get('device')}", flush=True)
    print(
        f"[CONFIG] TASK={prof_key}({prof['cn_name']}) ARM={arm_group} MODE={'LIVE' if is_live else 'DRY_RUN'} "
        f"hover=+{hover_cm:.1f}cm row2_extra_x=+{row2_extra_x_cm:.1f}cm",
        flush=True,
    )

    kin_cls = get_right_arm_kinematics_class() if use_arm == "right" else LeftArmKinematics
    kin = kin_cls(URDF_PATH, gripper_tip_z=0.135)
    r = robot
    if is_live:
        st_c = r.start_controller(arm_group)
        print(f"start_controller({arm_group}) -> {st_c}", flush=True)
        if st_c != ControlStatus.SUCCESS:
            raise RuntimeError(f"start_controller({arm_group}) failed: {st_c}")
        time.sleep(0.20)

    max_attempts = 1 + (max(0, int(max_retries)) if is_live else 0)
    for attempt in range(1, max_attempts + 1):
        if stop_flag_fn():
            break
        print(f"\n================ CALIBRATED GRASP [{prof['cn_name']}] {attempt}/{max_attempts} ================", flush=True)

        # 1. 安全复位到对应手臂初始位姿
        if is_live and (not no_reset or attempt > 1):
            q_chk = [float(v) for v in r.get_joint_positions(joint_groups=[arm_group])]
            if max(abs(a - b) for a, b in zip(q_chk, arm_start_q)) > 0.25:
                print(f"[Step 1] {arm_group} away from START_Q -> 4-stage safe lift & return...", flush=True)
                st_r = safe_lift_retreat_and_return_arm(
                    r, kin, use_arm, lift_m=0.05, collinear_y_m=0.22,
                    post_collinear_lift_m=0.12, open_gripper_after_lift=True,
                )
            else:
                print(f"[Step 1] Opening {grip_name} (100mm) & aligning START_Q...", flush=True)
                r.set_gripper_command(grip_name, START_GRIP_M, 0.08, 15.0, False)
                time.sleep(0.45)
                st_r = r.set_joint_positions(arm_start_q, [arm_group], [], True, 0.35, 12.0)
            if st_r != ControlStatus.SUCCESS:
                raise RuntimeError(f"Reset {arm_group} failed: {st_r}")
            time.sleep(0.25)

        kin.anchor_from_live_robot(r)
        live_poses = {}
        for pkey, pcfg in prof["poses"].items():
            T_p = kin.fk_base_tip(pcfg["q"])
            live_poses[pkey] = {
                "q": pcfg["q"],
                "rel_xy": pcfg["rel_xy"],
                "z_grasp": float(T_p[2, 3]) + pcfg["z_adj"] + float(z_offset_cm) / 100.0,
                "R_grasp": T_p[:3, :3].copy(),
            }

        # 2. 头部相机 SAM 3 识别目标
        bgr_h = decode_bgr(r.get_rgb_data(SensorType.HEAD_LEFT_CAMERA))
        if bgr_h is None:
            raise RuntimeError("HEAD_LEFT_CAMERA unavailable")
        if prof["use_tray_zone_only"]:
            cands, used_p = detect_zone_toys(sam3_url, bgr_h, prof["u_range"], prof["v_range"], min_score=0.35, target_color=prof["color"])
        else:
            raw_cands, _, used_p = sam3_find_targets(
                sam3_url, bgr_h, prof["sam_prompt"], prof["color"], "head_left", min_score=0.35, return_mask=False
            )
            # 按新 A 点 u_range / v_range 过滤，防止跨托盘误选
            cands = [
                c for c in raw_cands
                if prof["u_range"][0] <= float(c["center_xy"][0]) <= prof["u_range"][1]
                and prof["v_range"][0] <= float(c["center_xy"][1]) <= prof["v_range"][1]
            ]
            if not cands and raw_cands:
                raw_uvs = [(round(float(c["center_xy"][0]), 1), round(float(c["center_xy"][1]), 1), round(float(c["score"]), 2)) for c in raw_cands[:6]]
                print(f"  [FILTER_DEBUG] raw_cands={raw_uvs} all outside u={prof['u_range']} v={prof['v_range']}", flush=True)
        if not cands:
            print(f"[Step 2] TARGET_NOT_FOUND: 视野内未识别到{prof['cn_name']}，安全中止。", flush=True)
            return False

        best_plan = None
        for idx, c in enumerate(cands):
            pkey, ar = pick_pose_key(prof_key, c["bbox_xyxy"])
            lp = live_poses[pkey]
            z_grasp, R_grasp = lp["z_grasp"], lp["R_grasp"]
            u, v = float(c["center_xy"][0]), float(c["center_xy"][1])
            xy = ray_to_plane_xy(r, u, v, z_grasp)
            if xy is None:
                continue
            extra_x = (row2_extra_x_cm / 100.0) if (xy[0] >= prof["row2_x_thresh"] and pkey not in ("ROW2_LEFT", "ROW2_MID")) else 0.0
            gx = xy[0] + lp["rel_xy"][0] + extra_x
            gy = xy[1] + lp["rel_xy"][1]
            if not (prof["ws_x"][0] <= gx <= prof["ws_x"][1] and prof["ws_y"][0] <= gy <= prof["ws_y"][1]):
                print(f"  [SKIP_WS #{idx}] uv=({u:.1f},{v:.1f}) xy=({xy[0]:.3f},{xy[1]:.3f}) grasp=({gx:.3f},{gy:.3f}) out of ws_x={prof['ws_x']} ws_y={prof['ws_y']}", flush=True)
                continue
            p_grasp = np.array([gx, gy, z_grasp], dtype=np.float64)
            # 右臂高空过境抬高 +5cm（+19cm）以越过托盘/篮子边缘；左臂保持 +14cm 避免 j6 腕部俯仰逼近限位
            eff_hover_cm = (hover_cm + 5.0) if use_arm == "right" else hover_cm
            z_hover = min(1.25 if use_arm == "right" else 1.22, z_grasp + eff_hover_cm / 100.0)
            p_hover = np.array([gx, gy, z_hover], dtype=np.float64)
            if prof["anti_torso_left_entry"]:
                if use_arm == "right":
                    p_entry = np.array([max(0.46, gx), min(-0.22, gy), z_hover], dtype=np.float64)
                elif prof_key == "cow":
                    # 蓝色小牛防撞左柜框：先在左肩内侧安全走廊 y∈[0.18, 0.26] 高空前伸至目标前方，再小幅平移到目标上方
                    safe_y = min(0.26, max(0.18, gy))
                    p_entry = np.array([max(0.42, gx - 0.06), safe_y, z_hover], dtype=np.float64)
                else:
                    p_entry = np.array([max(0.46, gx), max(0.22, gy), z_hover], dtype=np.float64)
            else:
                p_entry = np.array([max(0.24, gx - 0.14), gy, z_hover], dtype=np.float64)
            q_grasp, err_g, _ = kin.solve_ik_tip(p_grasp, R_grasp, lp["q"], max_iter=90, rot_weight=0.22)
            # 高空悬停与入口过境点释放姿态权重(rot_weight=0.0)，防止 j6/j2 在高空过境时逼近硬件限位，下探至 q_grasp 时再精确对齐示教姿态
            q_hover, err_h, _ = kin.solve_ik_tip(p_hover, R_grasp, q_grasp, max_iter=90, rot_weight=0.0)
            q_entry, err_e, _ = kin.solve_ik_tip(p_entry, R_grasp, q_hover, max_iter=90, rot_weight=0.0)
            if err_g > prof["ik_err_max"] or err_h > 0.025:
                continue
            row_tier = 0 if xy[0] <= prof["near_2_rows_x"] else 1
            # 蓝色小牛优先抓靠内侧(y较小，远离左柜墙)；红虎左臂靠左；右臂靠右；始终前排优先(xy[0]小)
            if prof_key == "cow":
                y_pref = round(gy, 3)
            else:
                y_pref = round(gy, 3) if use_arm == "right" else -round(gy, 3)
            dist_rank = (row_tier, round(xy[0], 2), y_pref)
            tier_tag = "NEAR_2_ROWS" if row_tier == 0 else "FAR_ROW"
            ex_tag = f" +{row2_extra_x_cm:.0f}cmX" if extra_x > 0 else ""
            print(
                f"  [CAND #{idx} {tier_tag} {pkey}(ar={ar:.2f}){ex_tag}] score={c['score']:.3f} uv=({u:.1f},{v:.1f}) -> "
                f"xy=({xy[0]:.3f},{xy[1]:.3f}) -> grasp=({gx:.3f},{gy:.3f},{z_grasp:.3f})m "
                f"hover_z={z_hover:.3f}m ik_g={err_g*1000:.1f}mm ik_h={err_h*1000:.1f}mm",
                flush=True,
            )
            if best_plan is None or dist_rank < best_plan["rank"]:
                best_plan = {
                    "rank": dist_rank,
                    "pose_tag": pkey,
                    "cand": c,
                    "p_grasp": p_grasp,
                    "q_grasp": q_grasp,
                    "q_hover": q_hover,
                    "q_entry": q_entry if err_e <= 0.025 else None,
                    "err_g": err_g,
                }

        if best_plan is None:
            print(f"[Step 2] 所有检测到的{prof['cn_name']}均超出{arm_group}安全可达范围，安全中止。", flush=True)
            return False

        # 右臂：先展开到外侧高空安全过渡点（x=0.36, y=-0.26, z=z_hover），彻底远离 j6 限位且越过托盘边缘；
        # 左臂：不在 START_Q 原地硬抬（START_Q 的 j6=-0.744 紧贴 -0.822 限位），直接走高空安全走廊 q_entry
        q_prelift = None
        prelift_desc = "skip(left_arm_safe)"
        if use_arm == "right":
            z_pre_r = float(best_plan["p_grasp"][2]) + (hover_cm + 5.0) / 100.0
            z_pre_r = min(1.25, z_pre_r)
            p_pre_r = np.array([0.36, -0.26, z_pre_r], dtype=np.float64)
            lp_best = live_poses[best_plan["pose_tag"]]
            q_pre_cand, err_pre, _ = kin.solve_ik_tip(
                p_pre_r, lp_best["R_grasp"], best_plan["q_entry"] if best_plan["q_entry"] is not None else best_plan["q_hover"],
                max_iter=80, rot_weight=0.0,
            )
            if err_pre <= 0.025:
                q_prelift = q_pre_cand
                prelift_desc = f"right_high_unfold(z={z_pre_r:.3f}m, ik={err_pre*1000:.1f}mm)"

        print(
            f"[Step 2] LOCKED nearest {prof_key} [{best_plan['pose_tag']}] ({used_p}) score={best_plan['cand']['score']:.3f} | "
            f"grasp_tip={best_plan['p_grasp'].round(3).tolist()}m (ik={best_plan['err_g']*1000:.1f}mm) | "
            f"prelift={prelift_desc}",
            flush=True,
        )

        if not is_live:
            print(f"\n>>> [DRY_RUN_OK] {prof['cn_name']}标定相对位姿视觉定位与 IK 校验通过（未下发运动）。", flush=True)
            return True

        # 3. (右臂高空展开) -> 高空入口 -> 高空悬停 -> 垂直下探 -> 合爪 + 微抬 + 三路 OR 判别
        if q_prelift is not None:
            print(f"[Step 3-0/5] Right arm high unfold above tray rim ({prelift_desc}, {speed:.2f} rad/s)...", flush=True)
            st_pre = r.set_joint_positions(q_prelift, [arm_group], [], True, speed, 8.0)
            if st_pre != ControlStatus.SUCCESS:
                raise RuntimeError(f"Pre-lift move failed: {st_pre}")
            time.sleep(0.02)

        if best_plan["q_entry"] is not None:
            print(f"[Step 3a/5] Moving {arm_group} to high entry ({speed:.2f} rad/s)...", flush=True)
            st0 = r.set_joint_positions(best_plan["q_entry"], [arm_group], [], True, speed, 12.0)
            if st0 != ControlStatus.SUCCESS:
                raise RuntimeError(f"High entry move failed: {st0}")
            time.sleep(0.03)

        print(f"[Step 3b/5] Moving {arm_group} to high hover ({speed:.2f} rad/s)...", flush=True)
        st1 = r.set_joint_positions(best_plan["q_hover"], [arm_group], [], True, speed, 12.0)
        if st1 != ControlStatus.SUCCESS:
            raise RuntimeError(f"Hover move failed: {st1}")
        if prof_key == "chick":
            # 黄色小鸡相邻间距约 8.9cm，下探前将右夹爪预收至 66mm，防止 100mm 满开口跨抓两只小鸡
            print(f"[Step 3c/5] Pre-shaping {grip_name} to 66mm (anti double-chick grasp)...", flush=True)
            r.set_gripper_command(grip_name, 0.066, 0.10, 15.0, False)
            time.sleep(0.25)
        else:
            time.sleep(0.04)

        print(f"[Step 4/5] Descending {arm_group} vertically to calibrated relative grasp pose ({descend_speed:.2f} rad/s)...", flush=True)
        st2 = r.set_joint_positions(best_plan["q_grasp"], [arm_group], [], True, descend_speed, 10.0)
        if st2 != ControlStatus.SUCCESS:
            raise RuntimeError(f"Descend move failed: {st2}")
        time.sleep(0.06)

        eff_force = max(float(grip_force), 30.0) if prof_key == "chick" else float(grip_force)
        print(f"[Step 5/5] Closing {grip_name} (0mm, {eff_force:.0f}N) + settle {grip_settle_s:.2f}s...", flush=True)
        r.set_gripper_command(grip_name, 0.0, 0.10, eff_force, False)
        _ = wait_gripper_settled_arm(r, grip_name, min_wait_s=grip_settle_s, max_wait_s=grip_settle_s + 0.35)

        T_now = kin.fk_base_tip([float(v) for v in r.get_joint_positions(joint_groups=[arm_group])])
        p_chk_up = T_now[:3, 3].copy()
        p_chk_up[2] = min(1.22, p_chk_up[2] + 0.04)
        q_chk_up, e_chk, _ = kin.solve_ik_tip(p_chk_up, T_now[:3, :3], best_plan["q_grasp"], max_iter=60, rot_weight=0.0)
        if e_chk <= 0.025:
            r.set_joint_positions(q_chk_up, [arm_group], [], True, 0.40, 6.0)
            time.sleep(0.06)

        grasped, ginfo = verify_grasp_3way_arm(r, use_arm, target_color=prof["color"], min_width_mm=3.5, max_width_mm=86.0)
        print(
            f"  -> [3-WAY GRASP CHECK] grasped={grasped} | "
            f"width={ginfo['width_mm']}mm(ok={ginfo['width_ok']}) "
            f"effort={ginfo['effort']}(ok={ginfo['effort_ok']}) "
            f"vision(d405={ginfo['z_d405_cm']}cm,col={ginfo['color_r']},ok={ginfo['vision_ok']})",
            flush=True,
        )

        if grasped:
            retreat_lift_m = 0.09 if prof_key == "chick" else (0.08 if prof_key in ("tiger", "tiger_right") else 0.04)
            print(f"[RETREAT] 三路判别确认已夹住{prof['cn_name']}！先抬升 +{retreat_lift_m*100:.0f}cm 再高速安全回 START_Q（保持闭合不松爪）...", flush=True)
            st_ret = safe_lift_retreat_and_return_arm(
                r, kin, use_arm, lift_m=retreat_lift_m, collinear_y_m=0.22,
                post_collinear_lift_m=0.12, open_gripper_after_lift=False,
            )
            time.sleep(0.10)
            grasped_f, ginfo_f = verify_grasp_3way_arm(r, use_arm, target_color=prof["color"], min_width_mm=3.5, max_width_mm=86.0)
            print(
                f"[RETREAT DONE] status={st_ret} | grasped={grasped_f} "
                f"width={ginfo_f['width_mm']}mm effort={ginfo_f['effort']} vision_ok={ginfo_f['vision_ok']}（保持闭合不松开）",
                flush=True,
            )
            if grasped_f:
                print(f"\n>>> [SUCCESS] {prof['cn_name']}抓取成功并保持在初始位姿！", flush=True)
                return True
            print(f">>> [DROPPED] 回退过程中玩偶脱落 ({ginfo_f})", flush=True)
        else:
            print(f"[EMPTY_GRASP] 三路均未检测到玩偶，判定空抓 ({ginfo})", flush=True)

        if attempt < max_attempts:
            print(f">>> [RETRY] 安全抬起并准备第 {attempt + 1}/{max_attempts} 轮重试...", flush=True)
        else:
            print("\n>>> [FAILED] 达到最大重试次数，安全抬起复位...", flush=True)
            safe_lift_retreat_and_return_arm(
                r, kin, use_arm, lift_m=0.05, collinear_y_m=0.22,
                post_collinear_lift_m=0.12, open_gripper_after_lift=True,
            )
    return False


def main():
    parser = argparse.ArgumentParser(description="Galbot G1 视觉标定相对位姿三合一抓取脚本 (cow / tiger / chick)")
    parser.add_argument("--task", choices=["cow", "tiger", "chick"], required=True, help="目标玩偶：cow / tiger / chick")
    parser.add_argument("--arm", choices=["left", "right"], default=None, help="可选指定抓取手臂（默认牛/虎左臂、鸡右臂）")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="只读视觉定位与 IK 校验（默认，不动真机）")
    mode.add_argument("--live", action="store_true", help="受控真机闭环抓取")
    parser.add_argument("--sam3-url", default="http://192.168.31.37:8001", help="SAM 3 服务地址（GPU 0）")
    parser.add_argument("--hover-cm", type=float, default=14.0, help="高空悬停高度 cm（默认 14.0cm）")
    parser.add_argument("--z-offset-cm", type=float, default=0.0, help="额外抓取高度微调 cm（+抬高/-压低，默认 0.0）")
    parser.add_argument("--row2-extra-x-cm", type=float, default=3.0, help="第二排及更远排额外前伸补偿 cm（默认 +3.0cm）")
    parser.add_argument("--speed", type=float, default=0.35, help="接近运动速度 rad/s（默认 0.35）")
    parser.add_argument("--descend-speed", type=float, default=0.20, help="垂直下探速度 rad/s（默认 0.20）")
    parser.add_argument("--grip-force", type=float, default=22.0, help="合爪力度 N（默认 22N）")
    parser.add_argument("--grip-settle-s", type=float, default=1.40, help="合爪停稳等待时间 s（默认 1.40s）")
    parser.add_argument("--max-retries", type=int, default=2, help="空抓自动重试次数（默认 2，共最多 3 轮）")
    parser.add_argument("--no-reset", action="store_true", help="首轮不复位至 START_Q（调试用）")
    args = parser.parse_args()

    is_live = bool(args.live) and (not args.dry_run)
    stop_flag = False
    def _on_sig(sig, frame):
        nonlocal stop_flag
        stop_flag = True
    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    r = GalbotRobot()
    assert r.init({
        SensorType.HEAD_LEFT_CAMERA,
        SensorType.LEFT_ARM_CAMERA,
        SensorType.LEFT_ARM_DEPTH_CAMERA,
        SensorType.RIGHT_ARM_CAMERA,
        SensorType.RIGHT_ARM_DEPTH_CAMERA,
    }), "GalbotRobot init failed"

    try:
        time.sleep(1.2)
        bms = r.get_bms_information()
        print(f"BMS: charging={bms.get('charging_status')} soc={bms.get('battery_level'):.1f}%", flush=True)
        if is_live and bms.get("charging_status") is not False:
            raise RuntimeError("Robot is charging; refusing LIVE motion")

        ok = run_calibrated_grasp(
            robot=r,
            task=args.task,
            arm=args.arm,
            is_live=is_live,
            sam3_url=args.sam3_url,
            hover_cm=args.hover_cm,
            z_offset_cm=args.z_offset_cm,
            row2_extra_x_cm=args.row2_extra_x_cm,
            speed=args.speed,
            descend_speed=args.descend_speed,
            grip_force=args.grip_force,
            grip_settle_s=args.grip_settle_s,
            max_retries=args.max_retries,
            no_reset=args.no_reset,
            stop_flag_fn=lambda: stop_flag,
        )
        if not ok:
            sys.exit(1)
    finally:
        r.request_shutdown()
        r.wait_for_shutdown()
        r.destroy()


if __name__ == "__main__":
    main()
