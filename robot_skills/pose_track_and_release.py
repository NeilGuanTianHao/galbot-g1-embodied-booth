#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Galbot G1 骨架姿态视觉对齐（Orin TensorRT FP16 YOLOv8n-pose）+ 腕部力矩感应自动松爪 一体化控制
适配设备：G1 SN=R001GBDDAAAE0706（192.168.31.167），支持 --arm left / --arm right

核心升级（相比旧版肤色 + 全图 StereoSGBM）：
1. 【纯 Orin GPU TensorRT FP16 骨架推理（5~8 ms/帧，零 torch/pycuda 依赖）】
   - 直接调用机载 tensorrt + ctypes(libcudart.so) 运行 yolov8n-pose_fp16.engine (416x416)
   - 检测人体 17 个关键点（肩 5/6、肘 7/8、腕 9/10），0.4 m ~ 2.5 m 远近通吃，
     完全不受衣着颜色、灯光、背景木桌或人脸干扰！
2. 【肘部 + 小臂姿态预测人手位置（提前量 + 主动伸手判别）】
   - 自动在人物左右臂中识别“正在主动伸过来接玩偶”的那只手（综合腕部抬起高度与前伸距离）；
   - 沿 肘部 -> 腕部 的小臂方向外推掌心位置（+22% 小臂长度，约 7~10 cm），
     哪怕手掌刚抬起、离得较远或被玩偶部分遮挡，都能提前精准对准！
3. 【局部稀疏双目测深（< 0.5 ms）+ 肩宽深度先验兜底】
   - 取消耗时的全图 StereoSGBM，仅在识别到的手/腕关键点周围做 1D 极线块匹配测深，
     远距离或低纹理时用人体肩宽（约 0.38 m）先验无缝兜底，视觉帧率直追相机原生帧率！
4. 【完整保留柔顺伺服与腕部力矩自动松爪闭环】
   - 0706 标定 URDF 双臂交付基准位姿 + ±30° 对称安全扇区；
   - One-Euro Filter + 精确解析解二阶临界阻尼平滑 + 滞回死区 + 距离自适应软速；
   - 自动去皮 + 摆臂惯性防误触护栏 + (||Δτ|| >= 0.35 Nm 或 ||ΔF|| >= 3.0 N, 持续 0.25 s) 自动松爪。

运行方式：
  # 只读测试（仅跑 GPU 骨架识别 + 打印目标角与力矩，不动臂不松爪）
  python3 -u /home/galbot/g1_tools/pose_track_and_release.py --arm left --dry-run

  # 实机完整交付（左臂 / 右臂）
  python3 -u /home/galbot/g1_tools/pose_track_and_release.py --arm left --live --speed 1.3
  python3 -u /home/galbot/g1_tools/pose_track_and_release.py --arm right --live --speed 1.3
"""

import argparse
from collections import deque
import ctypes
import math
import os
import signal
import sys
import time

# 自动补齐机器人端 SDK 环境（终端未加载 bashrc 也可直接运行）
os.environ.setdefault("GALBOT_CONFIG_DIR", "/userdata/config/pw1")
_ld = os.environ.get("LD_LIBRARY_PATH", "")
if "/data/galbot/lib" not in _ld:
    os.environ["LD_LIBRARY_PATH"] = "/usr/lib/aarch64-linux-gnu:/usr/local/cuda/lib64:/data/galbot/lib" + (":" + _ld if _ld else "")
    os.environ["PYTHONPATH"] = "/data/galbot/lib" + (":" + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")
    os.execv(sys.executable, [sys.executable] + sys.argv)
if "/data/galbot/lib" not in sys.path:
    sys.path.insert(0, "/data/galbot/lib")

import cv2
import numpy as np
import tensorrt as trt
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
        "ready_pose": [2.7225, -1.5382, -0.6290, -2.1685, -0.1197, -0.7432, 0.0225],
        "reach_sign": -1.0,  # j1 减小 -> 左大臂相对竖直向下基准位姿向前伸出
        "yaw_sign": -1.0,    # j3 减小 -> 左小臂向 +Y(左侧) 摆动跟随人手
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
        "ready_pose": [-2.7233, 1.5226, 0.5798, 2.0974, 0.0726, 0.7408, -0.0432],
        "reach_sign": 1.0,  # j1 增加 -> 右大臂相对竖直向下基准位姿向前伸出
        "yaw_sign": 1.0,    # j3 增加 -> 右小臂向 +Y(左侧) 摆动跟随人手（与左臂镜像符号）
        "yaw_min_deg": -30.0,
        "yaw_max_deg": 30.0,
        "shoulder_xy_default": (0.1079, -0.2086),
        "ee_z_default": 0.9394,
    },
}

STEREO_BASELINE_M = 0.06017
DEFAULT_ENGINE_PATH = "/home/galbot/g1_tools/models/yolov8n-pose_fp16.engine"

# COCO 17 关键点索引
KPT_L_SHOULDER, KPT_R_SHOULDER = 5, 6
KPT_L_ELBOW, KPT_R_ELBOW = 7, 8
KPT_L_WRIST, KPT_R_WRIST = 9, 10
KPT_L_HIP, KPT_R_HIP = 11, 12


# ============================================================
# 纯 ctypes(libcudart) + TensorRT 8.5 GPU 推理引擎（零 pycuda 依赖）
# ============================================================

def _load_cudart():
    for name in ("libcudart.so", "libcudart.so.11.0", "/usr/local/cuda/lib64/libcudart.so"):
        try:
            lib = ctypes.CDLL(name)
            break
        except OSError:
            continue
    else:
        raise RuntimeError("Cannot load libcudart.so")
    lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    lib.cudaMalloc.restype = ctypes.c_int
    lib.cudaFree.argtypes = [ctypes.c_void_p]
    lib.cudaFree.restype = ctypes.c_int
    lib.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    lib.cudaMemcpy.restype = ctypes.c_int
    lib.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.cudaStreamCreate.restype = ctypes.c_int
    lib.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
    lib.cudaStreamDestroy.restype = ctypes.c_int
    lib.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
    lib.cudaStreamSynchronize.restype = ctypes.c_int
    return lib


CUDA_MEMCPY_H2D = 1
CUDA_MEMCPY_D2H = 2


class TrtPoseRunner:
    """Orin GPU TensorRT FP16 YOLOv8n-pose 推理器 (输入 1x3x416x416, 输出 1x56x3549)"""

    def __init__(self, engine_path: str, input_size: int = 416):
        self.input_size = int(input_size)
        self.cudart = _load_cudart()
        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f:
            runtime = trt.Runtime(self.logger)
            self.engine = runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"Failed to load TensorRT engine: {engine_path}")
        self.context = self.engine.create_execution_context()

        # 解析绑定尺寸
        self.in_idx = 0
        self.out_idx = 1
        for i in range(self.engine.num_bindings):
            if self.engine.binding_is_input(i):
                self.in_idx = i
            else:
                self.out_idx = i
        self.in_shape = tuple(self.engine.get_binding_shape(self.in_idx))
        self.out_shape = tuple(self.engine.get_binding_shape(self.out_idx))
        self.in_nbytes = int(np.prod(self.in_shape)) * 4
        self.out_nbytes = int(np.prod(self.out_shape)) * 4

        self.d_in = ctypes.c_void_p()
        self.d_out = ctypes.c_void_p()
        assert self.cudart.cudaMalloc(ctypes.byref(self.d_in), self.in_nbytes) == 0
        assert self.cudart.cudaMalloc(ctypes.byref(self.d_out), self.out_nbytes) == 0
        self.stream = ctypes.c_void_p()
        assert self.cudart.cudaStreamCreate(ctypes.byref(self.stream)) == 0

        self.bindings = [0] * self.engine.num_bindings
        self.bindings[self.in_idx] = int(self.d_in.value)
        self.bindings[self.out_idx] = int(self.d_out.value)
        self.host_out = np.empty(self.out_shape, dtype=np.float32)

    def _preprocess(self, bgr):
        h, w = bgr.shape[:2]
        sz = self.input_size
        scale = min(sz / float(w), sz / float(h))
        nw, nh = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        pad_x = (sz - nw) // 2
        pad_y = (sz - nh) // 2
        canvas = np.full((sz, sz, 3), 114, dtype=np.uint8)
        canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        blob = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) * (1.0 / 255.0)
        return blob, scale, pad_x, pad_y

    def infer(self, bgr, conf_th=0.35, iou_th=0.50):
        """返回检测列表: [{'box': (x1,y1,x2,y2), 'conf': float, 'kpts': ndarray(17,3)}]"""
        blob, scale, pad_x, pad_y = self._preprocess(bgr)
        assert self.cudart.cudaMemcpy(self.d_in, blob.ctypes.data, self.in_nbytes, CUDA_MEMCPY_H2D) == 0
        self.context.execute_async_v2(self.bindings, int(self.stream.value))
        assert self.cudart.cudaStreamSynchronize(self.stream) == 0
        assert self.cudart.cudaMemcpy(self.host_out.ctypes.data, self.d_out, self.out_nbytes, CUDA_MEMCPY_D2H) == 0

        # 输出 shape (1, 56, N) -> 转置为 (N, 56)
        preds = self.host_out[0].T
        scores = preds[:, 4]
        keep = scores >= conf_th
        if not np.any(keep):
            return []
        preds = preds[keep]
        scores = scores[keep]

        # 框转换回原图坐标
        cx, cy, bw, bh = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
        x1 = (cx - 0.5 * bw - pad_x) / scale
        y1 = (cy - 0.5 * bh - pad_y) / scale
        x2 = (cx + 0.5 * bw - pad_x) / scale
        y2 = (cy + 0.5 * bh - pad_y) / scale

        boxes_xywh = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
        idxs = cv2.dnn.NMSBoxes(boxes_xywh, scores.tolist(), conf_th, iou_th)
        if len(idxs) == 0:
            return []

        results = []
        for idx in np.asarray(idxs).reshape(-1):
            k = preds[idx, 5:].reshape(17, 3).copy()
            k[:, 0] = (k[:, 0] - pad_x) / scale
            k[:, 1] = (k[:, 1] - pad_y) / scale
            results.append({
                "box": (float(x1[idx]), float(y1[idx]), float(x2[idx]), float(y2[idx])),
                "conf": float(scores[idx]),
                "kpts": k,
            })
        return results

    def close(self):
        try:
            if self.d_in.value:
                self.cudart.cudaFree(self.d_in)
            if self.d_out.value:
                self.cudart.cudaFree(self.d_out)
            if self.stream.value:
                self.cudart.cudaStreamDestroy(self.stream)
        except Exception:
            pass


# ============================================================
# 滤波器、坐标工具与腕部力矩自动松爪检测器
# ============================================================

class OneEuroFilter:
    def __init__(self, min_cutoff=1.2, beta=1.5, d_cutoff=1.0):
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
    buf = np.frombuffer(raw, dtype=np.uint8) if isinstance(raw, (bytes, bytearray)) else np.asarray(raw, dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _median(vals):
    s = sorted(vals)
    return s[len(s) // 2]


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
        txs, tys, tzs, fxs, fys, fzs = [], [], [], [], [], []
        for _ in range(samples * 2):
            d = robot.get_force_sensor_data(sensor, calibrated=False)
            if d and d.get("torque") and d.get("force"):
                t, f = d["torque"], d["force"]
                txs.append(float(t["x"])); tys.append(float(t["y"])); tzs.append(float(t["z"]))
                fxs.append(float(f["x"])); fys.append(float(f["y"])); fzs.append(float(f["z"]))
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
        if now is None:
            now = time.monotonic()
        if not data or not data.get("torque") or not data.get("force"):
            self.above_since = None
            return False, 0.0, 0.0, 0.0

        t, f = data["torque"], data["force"]
        tx, ty, tz = float(t["x"]), float(t["y"]), float(t["z"])
        fx, fy, fz = float(f["x"]), float(f["y"]), float(f["z"])

        dtx, dty, dtz = tx - self.base_t[0], ty - self.base_t[1], tz - self.base_t[2]
        dfx, dfy, dfz = fx - self.base_f[0], fy - self.base_f[1], fz - self.base_f[2]
        dt_norm = math.sqrt(dtx * dtx + dty * dty + dtz * dtz)
        df_norm = math.sqrt(dfx * dfx + dfy * dfy + dfz * dfz)

        if arm_moving_fast:
            self.above_since = None
            return False, dt_norm, df_norm, 0.0

        if dt_norm < 0.08 and df_norm < 0.8:
            a = self.adapt_alpha
            self.base_t[0] += a * dtx; self.base_t[1] += a * dty; self.base_t[2] += a * dtz
            self.base_f[0] += a * dfx; self.base_f[1] += a * dfy; self.base_f[2] += a * dfz

        if dt_norm >= self.torque_th_nm or df_norm >= self.force_th_n:
            if self.above_since is None:
                self.above_since = now
            held = now - self.above_since
            return (held >= self.hold_s), dt_norm, df_norm, held

        self.above_since = None
        return False, dt_norm, df_norm, 0.0


# ============================================================
# 骨架手部预测 + 局部稀疏双目测深（< 0.5 ms）
# ============================================================

def local_stereo_depth(gray_l, gray_r, u_full, v_full, fx, baseline_m, scale=0.5, z_min=0.35, z_max=2.6):
    """在关键点 (u_full, v_full) 周围做 1D 极线局部模板匹配测深，耗时 < 0.5 ms"""
    h, w = gray_l.shape[:2]
    u = int(round(u_full * scale))
    v = int(round(v_full * scale))
    r = 9  # 19x19 窗口
    if u < r + 4 or u >= w - r - 2 or v < r + 2 or v >= h - r - 2:
        return None
    fx_s = fx * scale
    d_min = max(2, int(fx_s * baseline_m / z_max))
    d_max = min(u - r, int(fx_s * baseline_m / z_min))
    if d_max <= d_min + 2:
        return None
    tpl = gray_l[v - r:v + r + 1, u - r:u + r + 1]
    # 右图中同一点位于 u_r = u - disp，因此搜索区间 [u - d_max - r, u - d_min + r]
    x_start = u - d_max - r
    x_end = u - d_min + r + 1
    if x_start < 0 or x_end > w or (x_end - x_start) < (2 * r + 3):
        return None
    strip = gray_r[v - r:v + r + 1, x_start:x_end]
    res = cv2.matchTemplate(strip, tpl, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if max_val < 0.55:
        return None
    u_r_best = x_start + max_loc[0] + r
    disp = float(u - u_r_best)
    if disp < 1.5:
        return None
    z = (fx_s * baseline_m) / disp
    if z_min <= z <= z_max:
        return z
    return None


class PoseHandTracker:
    """基于人体骨架（肩/肘/腕 + 小臂延长线）的人手 3D 位置预测器"""

    def __init__(self, runner: TrtPoseRunner, K_left, baseline_m=STEREO_BASELINE_M,
                 kpt_conf=0.35, max_dist=2.4):
        self.runner = runner
        self.fx = float(K_left[0])
        self.fy = float(K_left[4])
        self.cx = float(K_left[2])
        self.cy = float(K_left[5])
        self.baseline_m = float(baseline_m)
        self.kpt_conf = float(kpt_conf)
        self.max_dist = float(max_dist)
        self.prev_person_cx = None
        self.prev_arm_side = None
        self.prev_arm_time = 0.0
        self.z_sh_win = deque(maxlen=5)
        self.prot_win = deque(maxlen=5)
        self.drop_win = deque(maxlen=5)

    def _estimate_shoulder_stereo_depth(self, kpts, gray_l, gray_r):
        """用左右肩关键点自身做双目测深 + 5帧中值滤波（彻底消除单帧噪点与胸口遮挡）"""
        if gray_l is None or gray_r is None:
            return _median(list(self.z_sh_win)) if self.z_sh_win else None
        zs = []
        for idx in (KPT_L_SHOULDER, KPT_R_SHOULDER):
            k = kpts[idx]
            if k[2] >= self.kpt_conf:
                z_s = local_stereo_depth(gray_l, gray_r, float(k[0]), float(k[1]),
                                         self.fx, self.baseline_m, z_min=0.45, z_max=self.max_dist)
                if z_s is not None:
                    zs.append(z_s)
        if zs:
            # 若双肩都测到且差异不大取均值，若一侧被手遮挡偏近则取较远值（真实肩膀深度）
            z_cur = (max(zs) if abs(zs[0] - zs[1]) > 0.25 else 0.5 * (zs[0] + zs[1])) if len(zs) == 2 else zs[0]
            self.z_sh_win.append(z_cur)
        return _median(list(self.z_sh_win)) if self.z_sh_win else None

    def _estimate_person_depth(self, kpts, box, gray_l, gray_r):
        """估算人物距离（用于手部双目失败时的兜底）"""
        z_sh_st = self._estimate_shoulder_stereo_depth(kpts, gray_l, gray_r)
        if z_sh_st is not None:
            return z_sh_st
        ls, rs = kpts[KPT_L_SHOULDER], kpts[KPT_R_SHOULDER]
        if ls[2] >= self.kpt_conf and rs[2] >= self.kpt_conf:
            sh_px = math.hypot(ls[0] - rs[0], ls[1] - rs[1])
            if sh_px > 25.0:
                return max(0.45, min(self.max_dist, (self.fx * 0.38) / sh_px))
        bw = max(1.0, box[2] - box[0])
        return max(0.55, min(self.max_dist, (self.fx * 0.45) / bw))

    def detect(self, bgr_l, bgr_r, cam_pos, cam_R, now=None, debug=False):
        """
        返回: (hand_base_xyz, dbg_img_or_None, info_dict)
        """
        if now is None:
            now = time.monotonic()
        h, w = bgr_l.shape[:2]
        persons = self.runner.infer(bgr_l, conf_th=0.35, iou_th=0.50)
        if not persons:
            dbg = bgr_l.copy() if debug else None
            return None, dbg, {"persons": 0, "state": "NO_PERSON"}

        # 选择主要交付对象：优先面积大（近处）且靠近画面中央/上一帧人物中心
        def person_score(p):
            x1, y1, x2, y2 = p["box"]
            area = max(1.0, (x2 - x1) * (y2 - y1))
            pcx = 0.5 * (x1 + x2)
            center_pen = abs(pcx - 0.5 * w) / float(w)
            cont_bonus = 0.0
            if self.prev_person_cx is not None and abs(pcx - self.prev_person_cx) < 0.18 * w:
                cont_bonus = 0.35
            return (area / float(w * h)) * (1.0 - 0.4 * center_pen) + cont_bonus

        person = max(persons, key=person_score)
        box = person["box"]
        kpts = person["kpts"]
        self.prev_person_cx = 0.5 * (box[0] + box[2])

        # 仅在检测到人时才把左右图缩半转灰度（供局部 19x19 双目测深，< 1 ms）
        gray_l = gray_r = None
        if bgr_r is not None:
            sw, sh = w // 2, h // 2
            gray_l = cv2.cvtColor(cv2.resize(bgr_l, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            gray_r = cv2.cvtColor(cv2.resize(bgr_r, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)

        z_shoulders_st = self._estimate_shoulder_stereo_depth(kpts, gray_l, gray_r)
        z_person = z_shoulders_st if z_shoulders_st is not None else self._estimate_person_depth(kpts, box, gray_l, gray_r)
        ls_k, rs_k = kpts[KPT_L_SHOULDER], kpts[KPT_R_SHOULDER]
        if ls_k[2] >= self.kpt_conf and rs_k[2] >= self.kpt_conf:
            sh_w_px = max(30.0, math.hypot(ls_k[0] - rs_k[0], ls_k[1] - rs_k[1]))
        else:
            sh_w_px = max(30.0, 0.45 * (box[2] - box[0]))

        # 评估人物左右两条手臂，自动挑选“正在伸出接玩偶”的手臂
        arm_specs = [
            ("L", KPT_L_SHOULDER, KPT_L_ELBOW, KPT_L_WRIST),
            ("R", KPT_R_SHOULDER, KPT_R_ELBOW, KPT_R_WRIST),
        ]
        arm_cands = []
        for side_tag, i_sh, i_el, i_wr in arm_specs:
            sh_k, el_k, wr_k = kpts[i_sh], kpts[i_el], kpts[i_wr]
            has_wr = wr_k[2] >= self.kpt_conf
            has_el = el_k[2] >= self.kpt_conf
            has_sh = sh_k[2] >= self.kpt_conf
            if not has_wr and not has_el:
                continue

            if has_wr and has_el:
                # 沿 肘 -> 腕 的小臂方向外推 22% 小臂长度作为掌心位置
                du = float(wr_k[0] - el_k[0])
                dv = float(wr_k[1] - el_k[1])
                u_hand = float(wr_k[0]) + 0.22 * du
                v_hand = float(wr_k[1]) + 0.22 * dv
                src = "FORE_EXT"
            elif has_wr:
                u_hand, v_hand = float(wr_k[0]), float(wr_k[1])
                src = "WRIST"
            else:
                # 手腕被玩偶/夹爪遮挡时不跳去追肘部，避免产生 15~25° 瞬跳摆动
                continue

            u_hand = max(0.0, min(float(w - 1), u_hand))
            v_hand = max(0.0, min(float(h - 1), v_hand))

            # 局部双目测深（优先手腕处，其次手掌外推点），失败或离群则用人物距离 - 0.18m 兜底
            z_hand = None
            z_hand_is_stereo = False
            if gray_l is not None and gray_r is not None:
                z_try = local_stereo_depth(gray_l, gray_r, u_hand, v_hand, self.fx, self.baseline_m,
                                           z_min=0.35, z_max=self.max_dist)
                if z_try is not None and abs(z_try - z_person) <= 0.75:
                    z_hand = z_try
                    z_hand_is_stereo = True
            if z_hand is None:
                z_hand = max(0.40, z_person - 0.18)

            x_cam = (u_hand - self.cx) * z_hand / self.fx
            y_cam = (v_hand - self.cy) * z_hand / self.fy
            p_base = cam_pos + cam_R @ np.array([x_cam, y_cam, z_hand], dtype=np.float64)

            # 纯骨骼姿态伸手/收手判别（同源双目：肩部双目深度 - 手腕双目深度，零肩宽比例偏差）
            protrude_m = (z_shoulders_st - z_hand) if (z_hand_is_stereo and z_shoulders_st is not None) else None
            drop_norm = float(wr_k[1] - el_k[1]) / sh_w_px if (has_wr and has_el) else 0.0
            gesture_raw = "HOLD"

            # 伸手活跃度评分：越靠近机器人 + 腕部抬高（高于肘部或靠近胸高）得分越高
            reach_score = -float(p_base[0])  # X 越小表示离机器人越近（前伸越多）
            if has_wr and has_el and wr_k[1] < el_k[1] + 40:
                reach_score += 0.12  # 手腕抬起加分
            if has_wr and has_sh:
                # 小臂向外/向前伸展加分
                reach_score += 0.05 * min(1.0, math.hypot(wr_k[0] - sh_k[0], wr_k[1] - sh_k[1]) / max(40.0, 0.25 * w))
            # 强滞回偏好：延续上一帧同一侧手臂，防止站姿微动时 ARM_L <-> ARM_R 来回乱跳
            if self.prev_arm_side == side_tag and (now - self.prev_arm_time) < 2.5:
                reach_score += 0.35

            arm_cands.append((reach_score, side_tag, p_base, (u_hand, v_hand), z_hand, src, gesture_raw, protrude_m, drop_norm))

        if not arm_cands:
            dbg = bgr_l.copy() if debug else None
            # 手臂短暂遮挡时保持 HOLD，不误触发 RETRACT
            return None, dbg, {"persons": len(persons), "state": "NO_ARM", "gesture_raw": "HOLD"}

        arm_cands.sort(key=lambda item: item[0], reverse=True)
        _, side_tag, p_base, (uh, vh), z_hand, src, gesture_raw, protrude_m, drop_norm = arm_cands[0]
        if self.prev_arm_side is not None and self.prev_arm_side != side_tag:
            self.prot_win.clear()
            self.drop_win.clear()
        self.prev_arm_side = side_tag
        self.prev_arm_time = now

        # 5 帧中值滤波 + 宽滞回死区（[0.05m, 0.18m] 保持 HOLD），彻底消除静止时的双目/关键点抖动误触
        self.drop_win.append(float(drop_norm))
        drop_med = _median(list(self.drop_win))
        prot_filt = None
        if protrude_m is not None:
            self.prot_win.append(max(-0.15, min(0.75, float(protrude_m))))
        if self.prot_win:
            prot_filt = _median(list(self.prot_win))

        if drop_med >= 0.72 and (prot_filt is None or prot_filt <= 0.12):
            # 持续多帧手臂明显下垂在身侧 -> 明确收手
            gesture_raw = "RETRACT"
        elif prot_filt is not None and len(self.prot_win) >= 3:
            if prot_filt >= 0.18:
                gesture_raw = "REACH"
            elif prot_filt <= 0.05:
                gesture_raw = "RETRACT"
            else:
                gesture_raw = "HOLD"
        else:
            gesture_raw = "HOLD"

        dbg = None
        if debug:
            dbg = bgr_l.copy()
            x1, y1, x2, y2 = [int(v) for v in box]
            cv2.rectangle(dbg, (x1, y1), (x2, y2), (80, 200, 80), 2)
            # 绘制双臂骨架（肩-肘-腕）
            for s_i, e_i, w_i, col in [
                (KPT_L_SHOULDER, KPT_L_ELBOW, KPT_L_WRIST, (255, 180, 0)),
                (KPT_R_SHOULDER, KPT_R_ELBOW, KPT_R_WRIST, (0, 200, 255)),
            ]:
                for a, b in ((s_i, e_i), (e_i, w_i)):
                    if kpts[a][2] >= self.kpt_conf and kpts[b][2] >= self.kpt_conf:
                        cv2.line(dbg, (int(kpts[a][0]), int(kpts[a][1])),
                                 (int(kpts[b][0]), int(kpts[b][1])), col, 3)
                for idx in (s_i, e_i, w_i):
                    if kpts[idx][2] >= self.kpt_conf:
                        cv2.circle(dbg, (int(kpts[idx][0]), int(kpts[idx][1])), 6, col, -1)
            cv2.circle(dbg, (int(uh), int(vh)), 12, (0, 0, 255), 3)
            cv2.putText(
                dbg,
                f"ARM_{side_tag}({src}) X={p_base[0]:.2f} Y={p_base[1]:.2f} Z={p_base[2]:.2f}m",
                (max(10, int(uh) - 130), max(30, int(vh) - 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
            )

        return p_base, dbg, {
            "persons": len(persons),
            "arm": side_tag,
            "src": src,
            "z_m": z_hand,
            "state": f"POSE_{side_tag}",
            "gesture_raw": gesture_raw,
            "protrude_m": prot_filt,
            "drop_norm": drop_norm,
        }


# ============================================================
# 主控制循环
# ============================================================

def run_pose_delivery(existing_robot=None, existing_runner=None, argv=None):
    parser = argparse.ArgumentParser(description="Galbot G1 TensorRT 骨架视觉对齐 + 腕部力矩自动松爪")
    parser.add_argument("--arm", choices=["left", "right"], default="left", help="选择交付手臂 (left / right)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="实机完整闭环：骨架对齐 + 握紧自动松爪（默认）")
    mode.add_argument("--dry-run", action="store_true", help="只读联调：仅打印骨架角度与力矩，不动臂不松爪")
    parser.add_argument("--engine", default=DEFAULT_ENGINE_PATH, help="TensorRT FP16 引擎路径")

    # 柔顺快响应伺服参数
    parser.add_argument("--speed", type=float, default=1.3, help="最大关节速度 rad/s（默认 1.3）")
    parser.add_argument("--deadzone-deg", type=float, default=1.5, help="远距起动滞回死区（度，默认 1.5）")
    parser.add_argument("--stop-deg", type=float, default=0.6, help="跟随到位停止阈值（度，默认 0.6）")
    parser.add_argument("--freeze-dist", type=float, default=0.26, help="人手靠近夹爪该距离(m)内锁稳偏航等接（默认 0.26）")
    parser.add_argument("--unfreeze-dist", type=float, default=0.36, help="人手撤离至该距离(m)外恢复偏航跟随（默认 0.36）")
    # 大臂肩+肘联动水平匀速伸缩参数（人收手 -> 夹爪水平匀速前伸；人伸手 -> 夹爪水平匀速收回至大臂竖直向下基准位姿）
    parser.add_argument("--reach-max-deg", type=float, default=30.0, help="人收手时大臂相对竖直向下基准位姿的最大前伸角（度，默认 30 ≈ 水平前伸 13cm，0=关闭）")
    parser.add_argument("--reach-lin-speed", type=float, default=0.24, help="夹爪水平前伸/后退匀速线速度 m/s（默认 0.24 m/s）")
    parser.add_argument("--gesture-hold-s", type=float, default=0.14, help="骨骼伸手/收手姿态防抖确认时间 s（默认 0.14）")
    parser.add_argument("--use-motion-fk", action="store_true", help="启用 GalbotMotion FK 覆写默认肩部坐标")
    parser.add_argument("--save-debug", default="", help="保存最新骨架调试图路径（默认空=关闭磁盘写入以提升帧率）")

    # 腕部力矩自动松爪参数
    parser.add_argument("--torque-th", type=float, default=0.35, help="去皮力矩模长松爪阈值 Nm（默认 0.35）")
    parser.add_argument("--force-th", type=float, default=3.0, help="去皮力模长松爪阈值 N（默认 3.0）")
    parser.add_argument("--hold-s", type=float, default=0.25, help="握紧持续防抖时间 s（默认 0.25）")
    parser.add_argument("--open-width", type=float, default=0.10, help="松爪目标宽度 m（默认 0.10）")
    parser.add_argument("--closed-width-mm", type=float, default=2.5, help="夹爪完全闭合判定阈值 mm（默认 2.5）")
    parser.add_argument("--closed-hold-s", type=float, default=0.35, help="夹爪完全闭合持续判定时长 s（默认 0.35）")
    parser.add_argument("--open-speed", type=float, default=0.08, help="松爪速度 m/s（默认 0.08）")
    parser.add_argument("--require-hand-seen", action="store_true", help="仅在骨架识别到人手后才允许触发松爪")
    parser.add_argument("--loop", action="store_true", help="松爪后不退出，3 秒后回正并重新去皮继续下一轮")
    parser.add_argument("--duration", type=float, default=0.0, help="最大运行时长（秒），0 表示持续直到交付完成或 Ctrl+C")
    args = parser.parse_args(argv)

    is_live = not bool(args.dry_run)
    max_speed = max(0.25, min(float(args.speed), 2.0))
    start_deadzone_rad = math.radians(max(0.6, float(args.deadzone_deg)))
    stop_deadzone_rad = math.radians(max(0.25, min(float(args.stop_deg), float(args.deadzone_deg) * 0.6)))

    prof = ARM_PROFILES[args.arm]
    arm_group = prof["group"]
    wrist_sensor = prof["wrist_sensor"]
    gripper = prof["gripper"]
    base_pose = list(prof["base_pose"])
    ready_pose = list(prof["ready_pose"])
    q1_base = base_pose[0]
    q4_base = base_pose[3]
    reach_sign = float(prof["reach_sign"])
    upper_arm_len = 0.263  # G1 上臂有效长度 (m)
    reach_max_rad = math.radians(max(0.0, min(float(args.reach_max_deg), 45.0)))
    reach_max_dist = upper_arm_len * math.sin(reach_max_rad)  # 最大水平前伸行程 (m)
    reach_lin_speed = max(0.05, min(float(args.reach_lin_speed), 0.35))
    q3_base = base_pose[2]
    yaw_sign = float(prof.get("yaw_sign", -1.0))
    q3_a = q3_base + yaw_sign * math.radians(prof["yaw_min_deg"])
    q3_b = q3_base + yaw_sign * math.radians(prof["yaw_max_deg"])
    q3_min, q3_max = min(q3_a, q3_b), max(q3_a, q3_b)

    stop_flag = False

    def _on_sig(signum, frame):
        nonlocal stop_flag
        stop_flag = True

    if existing_robot is None:
        signal.signal(signal.SIGINT, _on_sig)
        signal.signal(signal.SIGTERM, _on_sig)

    own_runner = existing_runner is None
    own_robot = existing_robot is None
    if own_runner:
        print(f"Loading TensorRT Pose Engine: {args.engine} ...", flush=True)
        runner = TrtPoseRunner(args.engine, input_size=416)
    else:
        runner = existing_runner

    if own_robot:
        r = GalbotRobot()
        assert r.init({SensorType.HEAD_LEFT_CAMERA, SensorType.HEAD_RIGHT_CAMERA}), "GalbotRobot init failed"
    else:
        r = existing_robot
    try:
        if own_robot:
            time.sleep(2.0)
        bms = r.get_bms_information()
        print(f"BMS: charging={bms.get('charging_status')} soc={bms.get('battery_level'):.1f}%", flush=True)
        if is_live and bms.get("charging_status") is not False:
            raise RuntimeError("机器人处于充电状态，拒绝进入实机交付模式")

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
            f"horiz_reach=[0, +{reach_max_dist*100:.1f}cm @{reach_lin_speed:.2f}m/s] "
            f"release=(||dT||>={args.torque_th}Nm or ||dF||>={args.force_th}N, hold={args.hold_s}s)",
            flush=True,
        )

        # 1. 实机模式先摆到交付基准位姿（大臂竖直向下 + 小臂水平 = 最大后退/收手位姿）
        last_sent_q1 = q1_base
        last_sent_q3 = q3_base
        last_sent_q4 = q4_base
        if is_live:
            st_c = r.start_controller(arm_group)
            print(f"start_controller({arm_group}) -> {st_c}", flush=True)
            time.sleep(0.2)
            base_spd = 1.05 if not own_robot else 0.50
            print(f"Step 1/3: Moving to delivery base pose ({base_spd:.2f} rad/s)...", flush=True)
            st_b = r.set_joint_positions(base_pose, [arm_group], [], True, base_spd, 25.0)
            if st_b != ControlStatus.SUCCESS:
                raise RuntimeError(f"Failed to move to base pose: {st_b}")
            q_now = [float(v) for v in r.get_joint_positions(joint_groups=[arm_group])]
            last_sent_q1 = q_now[0]
            last_sent_q3 = q_now[2]
            last_sent_q4 = q_now[3]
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

        # 3. 启动 TensorRT 骨架追踪 + 大臂肩关节前后伸缩 + 腕部松爪并行循环
        tracker = PoseHandTracker(runner, K_left, baseline_m=baseline_m)
        flt = OneEuroFilter(min_cutoff=1.8, beta=2.2, d_cutoff=1.0)
        smooth_q3 = last_sent_q3
        smooth_v3 = 0.0
        smooth_t = time.monotonic()
        # 水平匀速伸缩状态：reach_dist ∈ [0.0, reach_max_dist] (m)
        # 0.0 = 大臂竖直向下+小臂水平（最大收手位姿），>0 时 j1 前摆 θ 同时 j4 等角反向补偿保持夹爪水平
        reach_dist = 0.0
        reach_v_lin = 0.0
        reach_t = time.monotonic()
        human_gesture = "REACH"      # 初始默认按人伸手态保持基准竖直向下位姿
        pending_gesture = None
        pending_since = 0.0
        last_gesture_switch_t = 0.0
        last_person_seen_t = time.monotonic()
        is_tracking_move = False
        is_grasp_frozen = False
        t_last_cmd = 0.0
        t_last_q1_cmd = 0.0
        hand_ever_seen = False

        t_start = time.monotonic()
        t_last_log = t_start
        t_last_dbg = 0.0
        frames = 0
        hits = 0
        deliveries = 0

        closed_since = None
        print("Step 3/3: TensorRT Pose tracking + torque/closed-gripper auto-release ACTIVE! (Ctrl+C to stop)", flush=True)

        while not stop_flag:
            now = time.monotonic()
            if args.duration > 0 and (now - t_start) >= args.duration:
                break

            # 先读腕部六维数据，用于“轻触即稳住手臂”与松爪判定
            wrist_data = r.get_force_sensor_data(wrist_sensor, calibrated=False)
            pkt_l = r.get_rgb_data(SensorType.HEAD_LEFT_CAMERA)
            pkt_r = r.get_rgb_data(SensorType.HEAD_RIGHT_CAMERA)
            img_l = decode_rgb(pkt_l)
            img_r = decode_rgb(pkt_r)

            yaw_deg_raw = None
            info = {}
            hand_xyz = None
            dbg_img = None
            dist_to_ee = None

            # 当前夹爪末端近似 3D 位置（用于近距离偏航锁稳区判断，含大臂前伸增量）
            yaw_cur = q3_base - last_sent_q3
            reach_cur = max(0.0, reach_sign * (last_sent_q1 - q1_base))
            ee_reach_xy = 0.47 + 0.28 * math.sin(reach_cur)
            ee_x = shoulder_x + ee_reach_xy * math.cos(yaw_cur)
            ee_y = shoulder_y + ee_reach_xy * math.sin(yaw_cur)

            # 提前计算当前原始增量（仅用于判断是否已有轻触，避免轻触玩偶时手臂乱躲）
            # 注意：大臂俯仰 j1 摆动会改变夹爪+玩偶重力在六维传感器上的投影（产生 ~2N 纯力偏移，但力矩增量仅 ~0.02Nm），
            # 因此：(1) 大臂/偏航刚运动完 0.30s 内不判 light_touch，且快速跟随新俯仰角的静态重力零点；
            #       (2) light_touch 以力矩增量为主（pre_dt >= 0.15Nm），避免俯仰重力投影永久锁死手臂！
            pre_dt, pre_df = 0.0, 0.0
            if wrist_data and wrist_data.get("torque") and wrist_data.get("force"):
                wt, wf = wrist_data["torque"], wrist_data["force"]
                dtx0 = float(wt["x"]) - wrist_det.base_t[0]
                dty0 = float(wt["y"]) - wrist_det.base_t[1]
                dtz0 = float(wt["z"]) - wrist_det.base_t[2]
                dfx0 = float(wf["x"]) - wrist_det.base_f[0]
                dfy0 = float(wf["y"]) - wrist_det.base_f[1]
                dfz0 = float(wf["z"]) - wrist_det.base_f[2]
                pre_dt = math.sqrt(dtx0 * dtx0 + dty0 * dty0 + dtz0 * dtz0)
                pre_df = math.sqrt(dfx0 * dfx0 + dfy0 * dfy0 + dfz0 * dfz0)
                # 大臂俯仰刚变化后，若力矩平稳（无人手握持），自动快速追踪新姿态下的重力投影零点
                if (now - t_last_q1_cmd) < 0.8 and pre_dt < 0.12:
                    wrist_det.base_f[0] += 0.35 * dfx0
                    wrist_det.base_f[1] += 0.35 * dfy0
                    wrist_det.base_f[2] += 0.35 * dfz0
                    wrist_det.base_t[0] += 0.15 * dtx0
                    wrist_det.base_t[1] += 0.15 * dty0
                    wrist_det.base_t[2] += 0.15 * dtz0
                    pre_df *= 0.65
                    pre_dt *= 0.85

            pitch_recently_moved = (abs(reach_v_lin) > 0.02) or ((now - t_last_q1_cmd) < 0.30)
            light_touch = (not pitch_recently_moved) and ((pre_dt >= 0.15) or (pre_df >= 3.2))

            want_q3_cmd = False
            q3_cmd = last_sent_q3
            want_reach_cmd = False
            q1_cmd = last_sent_q1
            q4_cmd = last_sent_q4

            if img_l is not None:
                save_now = bool(args.save_debug) and ((now - t_last_dbg) >= 0.5)
                hand_xyz, dbg_img, info = tracker.detect(img_l, img_r, cam_pos, cam_R, now=now, debug=save_now)
                frames += 1

                # 纯骨骼姿态判断：人收手 -> 机器人前伸；人伸手 -> 机器人收回至大臂竖直向下基准位姿
                # 加入 0.45s 切换冷却期，既跟手顺畅又防边界误触发
                if info.get("persons", 0) > 0:
                    last_person_seen_t = now
                    g_raw = info.get("gesture_raw", "HOLD")
                    if g_raw in ("REACH", "RETRACT") and g_raw != human_gesture and (now - last_gesture_switch_t) >= 0.45:
                        if pending_gesture != g_raw:
                            pending_gesture = g_raw
                            pending_since = now
                        elif (now - pending_since) >= args.gesture_hold_s:
                            human_gesture = g_raw
                            pending_gesture = None
                            last_gesture_switch_t = now
                            if human_gesture == "RETRACT":
                                print(">>> [HANDOVER_GESTURE] CUSTOMER_RETRACT", flush=True)
                            else:
                                print(">>> [HANDOVER_GESTURE] CUSTOMER_REACH", flush=True)
                    else:
                        pending_gesture = None
                else:
                    pending_gesture = None
                    # 无人超过 1.5s 自动温和收回至竖直向下基准位姿
                    if (now - last_person_seen_t) >= 1.5:
                        human_gesture = "REACH"

                if hand_xyz is not None:
                    hits += 1
                    hand_ever_seen = True
                    dist_to_ee = math.hypot(float(hand_xyz[0]) - ee_x, float(hand_xyz[1]) - ee_y)

                    # 近距离交付锁稳区（滞回：<= freeze_dist 或轻触玩偶即锁稳偏航；撤离 >= unfreeze_dist 且无接触才解锁）
                    if not is_grasp_frozen:
                        if dist_to_ee <= args.freeze_dist or light_touch:
                            is_grasp_frozen = True
                            is_tracking_move = False
                            smooth_v3 = 0.0
                            smooth_q3 = last_sent_q3
                    else:
                        if dist_to_ee >= args.unfreeze_dist and not light_touch:
                            is_grasp_frozen = False
                            smooth_t = now

                    dx = float(hand_xyz[0]) - shoulder_x
                    dy = float(hand_xyz[1]) - shoulder_y
                    yaw_raw = math.atan2(dy, dx)
                    yaw_deg_raw = math.degrees(yaw_raw)

                    if not is_grasp_frozen:
                        yaw_clamped_deg = max(prof["yaw_min_deg"], min(prof["yaw_max_deg"], yaw_deg_raw))
                        yaw_filt_rad = flt(math.radians(yaw_clamped_deg), now)
                        q3_raw_target = max(q3_min, min(q3_max, q3_base + yaw_sign * yaw_filt_rad))

                        # 精确解析解二阶临界阻尼平滑（ωn = 16.0 rad/s：极快跟手、零过冲）
                        dt_s = max(0.005, min(now - smooth_t, 0.20))
                        smooth_t = now
                        wn = 16.0
                        e = math.exp(-wn * dt_s)
                        d_pos = smooth_q3 - q3_raw_target
                        c2 = smooth_v3 + wn * d_pos
                        smooth_q3 = q3_raw_target + (d_pos + c2 * dt_s) * e
                        smooth_v3 = (smooth_v3 - wn * c2 * dt_s) * e
                        smooth_v3 = max(-max_speed, min(max_speed, smooth_v3))
                        smooth_q3 = max(q3_min, min(q3_max, smooth_q3))
                        q3_target = smooth_q3

                        # 中近区（dist_to_ee < 0.45m）柔和放大起动死区，越靠近夹爪越稳重
                        near_ratio = max(0.0, min(1.0, (0.45 - dist_to_ee) / max(0.05, 0.45 - args.freeze_dist)))
                        eff_start_dz = start_deadzone_rad + math.radians(3.0 * near_ratio)

                        err_q3 = abs(q3_target - last_sent_q3)
                        if not is_tracking_move:
                            if err_q3 >= eff_start_dz:
                                is_tracking_move = True
                        else:
                            if err_q3 <= stop_deadzone_rad and abs(smooth_v3) < 0.05:
                                is_tracking_move = False

                        if is_tracking_move and err_q3 >= stop_deadzone_rad:
                            want_q3_cmd = True
                            q3_cmd = q3_target
                else:
                    smooth_v3 *= 0.7
                    if light_touch:
                        is_grasp_frozen = True
                        is_tracking_move = False
                        smooth_v3 = 0.0

                # 夹爪水平匀速前进/后退控制（j1 前摆 θ + j4 等角反向补偿 -θ 保持小臂与夹爪全程水平）
                if reach_max_dist > 1e-4:
                    q1_lo = min(q1_base, q1_base + reach_sign * reach_max_rad)
                    q1_hi = max(q1_base, q1_base + reach_sign * reach_max_rad)
                    q4_lo = min(q4_base, q4_base - reach_sign * reach_max_rad)
                    q4_hi = max(q4_base, q4_base - reach_sign * reach_max_rad)
                    if light_touch:
                        reach_v_lin = 0.0
                        cur_theta = max(0.0, min(reach_max_rad, reach_sign * (last_sent_q1 - q1_base)))
                        reach_dist = upper_arm_len * math.sin(cur_theta)
                        reach_t = now
                    else:
                        dist_goal = reach_max_dist if human_gesture == "RETRACT" else 0.0
                        dt_r = max(0.005, min(now - reach_t, 0.20))
                        reach_t = now
                        diff_d = dist_goal - reach_dist
                        max_step_d = reach_lin_speed * dt_r
                        if abs(diff_d) <= max_step_d:
                            reach_dist = dist_goal
                            reach_v_lin = 0.0
                        else:
                            step_d = max_step_d if diff_d > 0.0 else -max_step_d
                            reach_dist = max(0.0, min(reach_max_dist, reach_dist + step_d))
                            reach_v_lin = step_d / dt_r

                        theta = math.asin(max(0.0, min(0.99, reach_dist / upper_arm_len)))
                        q1_target = max(q1_lo, min(q1_hi, q1_base + reach_sign * theta))
                        q4_target = max(q4_lo, min(q4_hi, q4_base - reach_sign * theta))
                        if (
                            abs(q1_target - last_sent_q1) >= math.radians(0.6)
                            or abs(q4_target - last_sent_q4) >= math.radians(0.6)
                            or (dist_goal == 0.0 and reach_dist == 0.0 and abs(last_sent_q1 - q1_base) > 1e-3)
                        ):
                            want_reach_cmd = True
                            q1_cmd = q1_target
                            q4_cmd = q4_target

                if is_live and (want_q3_cmd or want_reach_cmd) and (now - t_last_cmd) >= 0.02:
                    err_q3_c = abs(q3_cmd - last_sent_q3) if want_q3_cmd else 0.0
                    err_q1_c = abs(q1_cmd - last_sent_q1) if want_reach_cmd else 0.0
                    # 按所需角速度匹配水平匀速，同时不限制偏航跟踪速度
                    theta_now = max(0.0, reach_sign * (last_sent_q1 - q1_base))
                    reach_ang_speed = min(1.0, (reach_lin_speed / max(0.15, upper_arm_len * math.cos(theta_now))) * 1.15)
                    if want_q3_cmd:
                        dyn_speed = max(reach_ang_speed, min(max_speed, 0.35 + 3.5 * err_q3_c))
                    else:
                        dyn_speed = max(0.30, reach_ang_speed)
                    cmd = base_pose[:]
                    cmd[0] = q1_cmd
                    cmd[2] = q3_cmd
                    cmd[3] = q4_cmd
                    st = r.set_joint_positions(cmd, [arm_group], [], False, dyn_speed, 5.0)
                    if st == ControlStatus.SUCCESS:
                        if want_reach_cmd:
                            t_last_q1_cmd = now
                        last_sent_q1 = q1_cmd
                        last_sent_q3 = q3_cmd
                        last_sent_q4 = q4_cmd
                        t_last_cmd = now

            # 腕部力矩/力握紧监测通道（轻触或锁稳时完全放开灵敏度；大臂俯仰或偏航快速转动时防惯性/重力投影误触）
            arm_moving_fast = (not light_touch) and (
                ((not is_grasp_frozen) and ((abs(smooth_v3) > 0.25) or ((now - t_last_cmd) < 0.15 and is_tracking_move)))
                or pitch_recently_moved
            )
            can_arm_release = (not args.require_hand_seen) or hand_ever_seen
            triggered, dt_norm, df_norm, held = wrist_det.update(
                wrist_data,
                now=now,
                arm_moving_fast=(arm_moving_fast or not can_arm_release),
            )
            grip_mm = None
            closed_triggered = False
            closed_held = 0.0
            try:
                gs_live = r.get_gripper_state(gripper)
                if gs_live is not None:
                    grip_mm = float(gs_live.width) * 1000.0
            except Exception:
                grip_mm = None
            if (now - t_start) >= 0.8 and grip_mm is not None and grip_mm <= float(args.closed_width_mm):
                if closed_since is None:
                    closed_since = now
                closed_held = now - closed_since
                if closed_held >= float(args.closed_hold_s):
                    closed_triggered = True
            else:
                closed_since = None

            if dbg_img is not None and args.save_debug:
                txt = (
                    f"POSE({info.get('arm','')}/{info.get('src','')}) YAW={yaw_deg_raw:+.1f}deg | dT={dt_norm:.2f}Nm dF={df_norm:.1f}N"
                    if yaw_deg_raw is not None
                    else f"{info.get('state','NO_POSE')} | dT={dt_norm:.2f}Nm dF={df_norm:.1f}N"
                )
                cv2.putText(dbg_img, txt, (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 0), 2)
                cv2.imwrite(args.save_debug, dbg_img)
                t_last_dbg = now

            if (now - t_last_log) >= 0.4 or held > 0:
                fps = frames / max(now - t_start, 1e-3)
                reach_deg_cur = math.degrees(max(0.0, reach_sign * (last_sent_q1 - q1_base)))
                if hand_xyz is not None:
                    tag_freeze = " [HOLD_FOR_GRASP]" if is_grasp_frozen else (" (MOVING)" if arm_moving_fast else "")
                    d_str = f" d_ee={dist_to_ee:.2f}m" if dist_to_ee is not None else ""
                    pm = info.get("protrude_m")
                    p_str = f" prot={pm:+.2f}m" if pm is not None else f" drop={info.get('drop_norm', 0.0):+.2f}"
                    print(
                        f"[{now - t_start:5.1f}s] FPS={fps:4.1f} [{info.get('state','')}/{info.get('src','')}] "
                        f"G={human_gesture}{p_str} reach={reach_deg_cur:+4.1f}° "
                        f"HAND=({hand_xyz[0]:.2f},{hand_xyz[1]:.2f},{hand_xyz[2]:.2f})m{d_str} "
                        f"yaw={yaw_deg_raw:+5.1f}° q3={last_sent_q3:.3f} | "
                        f"||dT||={dt_norm:.3f}Nm ||dF||={df_norm:4.1f}N hold={held:.2f}s{tag_freeze}",
                        flush=True,
                    )
                else:
                    print(
                        f"[{now - t_start:5.1f}s] FPS={fps:4.1f} {info.get('state','NO_POSE')} "
                        f"G={human_gesture} reach={reach_deg_cur:+4.1f}° | "
                        f"||dT||={dt_norm:.3f}Nm ||dF||={df_norm:4.1f}N hold={held:.2f}s",
                        flush=True,
                    )
                t_last_log = now

            if triggered or closed_triggered:
                deliveries += 1
                cur_yaw_deg = math.degrees(q3_base - last_sent_q3)
                if triggered:
                    print(
                        f"\n>>> [交付触发 #{deliveries}] 识别到人手握紧玩偶！"
                        f" 对准偏航={cur_yaw_deg:+.1f}°, ||dT||={dt_norm:.3f} Nm, ||dF||={df_norm:.2f} N, 持续={held:.2f}s",
                        flush=True,
                    )
                else:
                    print(
                        f"\n>>> [交付触发 #{deliveries}] 检测到夹爪完全闭合 (width={grip_mm:.1f}mm <= {args.closed_width_mm:.1f}mm, 持续={closed_held:.2f}s)，判定物品已被取走！",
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
                closed_since = None
                if not args.loop:
                    if is_live and not stop_flag:
                        print(f">>> 交付完成，正在快速平滑收回 {arm_group} 恢复到准备姿态...", flush=True)
                        r.set_joint_positions(base_pose, [arm_group], [], True, 0.90, 12.0)
                        r.set_joint_positions(ready_pose, [arm_group], [], True, 1.00, 12.0)
                        print(">>> 已恢复到准备姿态！", flush=True)
                    break

                print("3 秒后回正基准位姿并重新去皮，等待下一轮交付...", flush=True)
                time.sleep(3.0)
                if not stop_flag:
                    if is_live:
                        r.set_joint_positions(base_pose, [arm_group], [], True, 0.3, 20.0)
                        last_sent_q1 = q1_base
                        last_sent_q3 = q3_base
                        last_sent_q4 = q4_base
                        smooth_q3 = q3_base
                        smooth_v3 = 0.0
                        reach_dist = 0.0
                        reach_v_lin = 0.0
                        human_gesture = "REACH"
                        pending_gesture = None
                        is_tracking_move = False
                        is_grasp_frozen = False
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
        if own_runner:
            runner.close()
        if own_robot:
            r.request_shutdown()
            r.wait_for_shutdown()
            r.destroy()


def main():
    run_pose_delivery()


if __name__ == "__main__":
    main()
