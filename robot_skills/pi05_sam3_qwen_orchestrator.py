#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Galbot G1 + SAM 3 + Qwen 32B + π0.5 自主抓取系统调度与执行脚本（方案 A）
运行在机器人本体（192.168.31.167），严格遵守《Galbot G1 + SAM 3 + Qwen 32B + π0.5 自主抓取系统技术实现方案》核心不变量：

1. 不改变已训练 π0.5 权重、归一化参数与原始 3 路 224x224 黑边等比 RGB + 8 维状态输入；
   SAM 3 的 mask/bbox/编号叠加图仅用于外围感知、Qwen 消歧、执行门控与结果验证，绝不输入 π0.5。
2. Qwen 仅输出结构化意图（JSON）、候选目标编号与已注册技能 ID，绝不输出关节角/轨迹/控制指令；
   当 Qwen 服务（:8002）未启动或启用 --ablation A/B 时，自动降级为确定性白名单规则解析器。
3. 完整状态机与数据契约：
   IDLE -> PLAN -> DETECT -> CONFIRM -> PRECHECK -> INFER/EXECUTE -> VERIFY -> RECOVERY/SAFE_STOP -> SUCCESS/FAILED
   全链路携带 task_id / task_epoch / frame_id 与本地单调时钟，支持消融实验 --ablation A|B|C|D。
4. 默认 --dry-run（只读分析，不下发任何真机运动）；需显式传入 --live 才进入受控真机执行。
"""

import argparse
import base64
from dataclasses import dataclass, field
import json
import math
import os
import re
import signal
import sys
import time
import urllib.error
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

import cv2
import numpy as np
from galbot_sdk.g1 import ControlStatus, GalbotOneFoxtrotSensor, GalbotRobot, SensorType

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
try:
    from sam3_visual_servo_grasp import (
        LeftArmKinematics,
        URDF_PATH,
        hsv_color_blob_candidates,
        sam3_find_target,
    )
    from pi05_sam3_hybrid_grasp import (
        check_wrist_proximity_grasp,
        run_wrist_micro_align,
        wait_gripper_settled,
    )
except Exception:
    LeftArmKinematics = None
    URDF_PATH = ""
    hsv_color_blob_candidates = None
    sam3_find_target = None
    check_wrist_proximity_grasp = None
    run_wrist_micro_align = None
    wait_gripper_settled = None


# ============================================================
# 1. 已验证技能白名单（Section 5.3：仅允许已验证的训练提示词执行）
# ============================================================

SKILL_REGISTRY = {
    "grasp_cow": {
        "enabled": True,
        "verified": True,
        "task_type": "grasp",
        "pi05_prompt": "Grasp the blue cow with the left hand.",
        "default_sam_prompt": "blue cow plush toy",
        "target_category": "cow",
        "color": "blue",
        "requires_reset": True,
        "default_pi05_url": "http://192.168.31.37:8105",  # GRASP V2 / 4500
    },
    "grasp_tiger": {
        "enabled": True,
        "verified": True,
        "task_type": "grasp",
        "pi05_prompt": "Grasp the red tiger with the left hand.",
        "default_sam_prompt": "red tiger plush toy",
        "target_category": "tiger",
        "color": "red",
        "requires_reset": True,
        "default_pi05_url": "http://192.168.31.37:8105",
    },
    "grasp_chick": {
        "enabled": True,
        "verified": True,
        "task_type": "grasp",
        "pi05_prompt": "Grasp the yellow chick with the left hand.",
        "default_sam_prompt": "yellow chick plush toy",
        "target_category": "chick",
        "color": "yellow",
        "requires_reset": True,
        "default_pi05_url": "http://192.168.31.37:8105",
    },
    "put_basket": {
        "enabled": True,
        "verified": True,
        "task_type": "put",
        "pi05_prompt": "Put into basket with the left hand",
        "default_sam_prompt": "basket",
        "target_category": "basket",
        "color": "",
        "requires_reset": False,
        "default_pi05_url": "http://192.168.31.37:8103",  # PUT v1 / 8526
    },
}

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

START_Q = [2.7226, -1.5382, -0.6290, -2.1685, -0.1197, -0.7431, 0.0224]
START_GRIP_M = 0.10


# ============================================================
# 2. 通用 HTTP / 图像工具（绝不污染 π0.5 原始观测）
# ============================================================

def http_post_json(url: str, payload: dict, timeout: float = 15.0) -> dict:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_get_json(url: str, timeout: float = 5.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def decode_bgr(pkt):
    if not pkt or not pkt.get("data"):
        return None
    raw = pkt["data"]
    buf = np.frombuffer(raw, dtype=np.uint8) if isinstance(raw, (bytes, bytearray)) else np.asarray(raw, dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def encode_jpeg_b64(bgr, quality: int = 90) -> str:
    if bgr is None:
        return ""
    ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return base64.b64encode(enc.tobytes()).decode("ascii") if ok else ""


def encode_pi05_letterbox_224_b64(bgr) -> str:
    """与 π0.5 训练契约 100% 一致的 224x224 黑边等比居中编码（仅处理原始无叠加 RGB）"""
    if bgr is None:
        return ""
    h, w = bgr.shape[:2]
    ratio = min(224.0 / w, 224.0 / h)
    nw, nh = round(w * ratio), round(h * ratio)
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    out = np.zeros((224, 224, 3), dtype=np.uint8)
    y0, x0 = (224 - nh) // 2, (224 - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = resized
    return encode_jpeg_b64(out, quality=90)


def clamp_q(q_vec):
    return [max(lo, min(hi, float(q_vec[j]))) for j, (lo, hi) in enumerate(LEFT_ARM_LIMITS)]


def bbox_iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 1e-6 else 0.0


def draw_numbered_overlay(bgr, candidates) -> np.ndarray:
    """仅用于传给 Qwen 消歧或保存离线调试图，绝不传入 π0.5！"""
    vis = bgr.copy()
    for idx, c in enumerate(candidates, start=1):
        x1, y1, x2, y2 = [int(round(v)) for v in c["bbox_xyxy"]]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 220, 255), 3)
        label = f"#{idx} ({c['score']:.2f})"
        cv2.putText(vis, label, (x1, max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 255), 2)
    return vis


# ============================================================
# 3. 数据契约（Section 9.2）
# ============================================================

@dataclass
class ObservationSnapshot:
    task_id: str
    task_epoch: int
    frame_id: str
    capture_mono: float
    head_bgr: object
    left_bgr: object
    right_bgr: object
    left_arm_q: list
    gripper_mm: float
    wrist_force: tuple = (0.0, 0.0, 0.0)
    wrist_torque: tuple = (0.0, 0.0, 0.0)

    def age_ms(self) -> float:
        return (time.monotonic() - self.capture_mono) * 1000.0


@dataclass
class ConfirmedTarget:
    task_id: str
    task_epoch: int
    target_id: str
    frame_id: str
    sam_prompt: str
    bbox_xyxy: list
    center_xy: list
    score: float
    area_ratio: float
    image_width: int
    image_height: int
    tracking_state: str = "CONFIRMED"
    capture_mono: float = field(default_factory=time.monotonic)


# ============================================================
# 4. System 2: Qwen 任务规划与多候选视觉消歧（Section 7）
# ============================================================

QWEN_SYSTEM_PROMPT = (
    "你是银河通用 Galbot G1 抓取系统的高层任务规划模块。"
    "仅负责理解用户意图、提取目标类别/颜色/相对位置及可执行任务，"
    "生成 SAM 3 适用的简短英文目标描述，并从给定技能白名单选取技能编号。"
    "无法判断或不在技能白名单中时，必须输出 need_confirmation=true，不得猜测。"
    "输出必须为纯 JSON 对象，不得包含多余文本。"
    "不得生成或下发关节角度、末端位姿、速度、夹爪控制命令；不得调用未注册技能。"
)


class QwenTaskPlanner:
    def __init__(self, base_url: str, model_name: str, enabled: bool = True, timeout: float = 20.0):
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.enabled = enabled
        self.timeout = timeout

    def is_available(self) -> bool:
        if not self.enabled or not self.base_url:
            return False
        try:
            http_get_json(f"{self.base_url}/models", timeout=2.5)
            return True
        except Exception:
            return False

    @staticmethod
    def _extract_json(text: str) -> dict:
        text = text.strip()
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise ValueError(f"No JSON object in Qwen response: {text[:200]}")
        return json.loads(m.group(0))

    @staticmethod
    def rule_fallback_plan(instruction: str) -> dict:
        """确定性中英文规则解析（用于 --ablation A/B 或 Qwen 未启动时）"""
        s = instruction.strip().lower()
        rel_loc = ""
        if any(k in s for k in ("左边", "左侧", "left")):
            rel_loc = "left"
        elif any(k in s for k in ("右边", "右侧", "right")):
            rel_loc = "right"
        elif any(k in s for k in ("中间", "中央", "center", "middle")):
            rel_loc = "center"

        if any(k in s for k in ("篮子", "放进", "放入", "放置", "basket", "put")):
            sid = "put_basket"
        elif any(k in s for k in ("奶牛", "蓝牛", "小牛", "cow", "blue")):
            sid = "grasp_cow"
        elif any(k in s for k in ("老虎", "红虎", "tiger", "red")):
            sid = "grasp_tiger"
        elif any(k in s for k in ("小鸡", "黄鸡", "chick", "chicken", "yellow")):
            sid = "grasp_chick"
        else:
            return {
                "intent": "UNKNOWN",
                "skill_id": "",
                "sam_prompt": "",
                "relative_location": rel_loc,
                "need_confirmation": True,
                "reason": "未匹配到已验证技能白名单（支持：蓝色奶牛 / 红色老虎 / 黄色小鸡 / 放篮子）",
                "planner_source": "rule_fallback",
                "latency_ms": 0.0,
            }

        sk = SKILL_REGISTRY[sid]
        return {
            "intent": "PUT" if sk["task_type"] == "put" else "GRASP",
            "skill_id": sid,
            "sam_prompt": sk["default_sam_prompt"],
            "relative_location": rel_loc,
            "need_confirmation": False,
            "reason": "matched verified skill whitelist",
            "planner_source": "rule_fallback",
            "latency_ms": 0.0,
        }

    def plan(self, instruction: str, head_bgr=None) -> dict:
        if not self.enabled:
            return self.rule_fallback_plan(instruction)

        skills_desc = {
            k: {
                "task_type": v["task_type"],
                "category": v["target_category"],
                "color": v["color"],
                "default_sam_prompt": v["default_sam_prompt"],
            }
            for k, v in SKILL_REGISTRY.items()
            if v.get("enabled") and v.get("verified")
        }
        user_text = (
            f"用户指令：{instruction}\n"
            f"已验证技能白名单：{json.dumps(skills_desc, ensure_ascii=False)}\n"
            '请严格输出 JSON：{"intent":"GRASP|PUT|UNKNOWN","skill_id":"白名单键名或空字符串",'
            '"sam_prompt":"简短英文目标词","relative_location":"left|right|center|",'
            '"need_confirmation":false,"reason":"简短原因"}'
        )

        content = [{"type": "text", "text": user_text}]
        if head_bgr is not None:
            b64 = encode_jpeg_b64(head_bgr, quality=80)
            if b64:
                content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                })

        t0 = time.monotonic()
        try:
            resp = http_post_json(
                f"{self.base_url}/chat/completions",
                {
                    "model": self.model_name,
                    "temperature": 0.0,
                    "max_tokens": 256,
                    "messages": [
                        {"role": "system", "content": QWEN_SYSTEM_PROMPT},
                        {"role": "user", "content": content},
                    ],
                },
                timeout=self.timeout,
            )
            dt_ms = (time.monotonic() - t0) * 1000.0
            raw_text = resp["choices"][0]["message"]["content"]
            parsed = self._extract_json(raw_text)
            parsed["planner_source"] = "qwen"
            parsed["latency_ms"] = round(dt_ms, 1)
            return parsed
        except Exception as exc:
            print(f"[QwenPlanner] Qwen 调用失败或不可达 ({exc})，降级为白名单规则解析", flush=True)
            fb = self.rule_fallback_plan(instruction)
            fb["qwen_error"] = str(exc)
            return fb

    def disambiguate(self, instruction: str, overlay_bgr, candidates: list) -> dict:
        """多目标歧义时，将带编号 bbox 的副本画面发给 Qwen 选择候选编号"""
        if not self.enabled or not candidates:
            return {"selected_index": None, "need_confirmation": True, "reason": "qwen_disabled"}
        b64 = encode_jpeg_b64(overlay_bgr, quality=85)
        summary = [
            {"index": i + 1, "score": c["score"], "center_xy": c["center_xy"], "bbox_xyxy": c["bbox_xyxy"]}
            for i, c in enumerate(candidates)
        ]
        prompt = (
            f"用户指令：{instruction}\n"
            f"图中用黄色框标注了 {len(candidates)} 个候选目标（编号 1..{len(candidates)}）："
            f"{json.dumps(summary, ensure_ascii=False)}\n"
            '请选择最符合用户指令的唯一编号，严格输出 JSON：'
            '{"selected_index":1,"need_confirmation":false,"reason":"简短说明"}；无法确认则 need_confirmation=true。'
        )
        t0 = time.monotonic()
        try:
            resp = http_post_json(
                f"{self.base_url}/chat/completions",
                {
                    "model": self.model_name,
                    "temperature": 0.0,
                    "max_tokens": 160,
                    "messages": [
                        {"role": "system", "content": QWEN_SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                            ],
                        },
                    ],
                },
                timeout=self.timeout,
            )
            parsed = self._extract_json(resp["choices"][0]["message"]["content"])
            parsed["latency_ms"] = round((time.monotonic() - t0) * 1000.0, 1)
            return parsed
        except Exception as exc:
            return {"selected_index": None, "need_confirmation": True, "reason": f"qwen_err:{exc}"}


# ============================================================
# 5. System 1 Perception: SAM 3 客户端与目标管理器（Section 6）
# ============================================================

class Sam3Client:
    def __init__(self, base_url: str, timeout: float = 10.0, score_thresh: float = 0.35):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.score_thresh = score_thresh

    def health(self) -> dict:
        return http_get_json(f"{self.base_url}/health", timeout=4.0)

    def segment(self, bgr, text_prompt: str, task_id: str, frame_id: str,
                camera_id: str = "head_left", return_mask: bool = False) -> dict:
        t0 = time.monotonic()
        res = http_post_json(
            f"{self.base_url}/v1/segment",
            {
                "image_b64": encode_jpeg_b64(bgr, quality=90),
                "text_prompt": text_prompt,
                "task_id": task_id,
                "frame_id": frame_id,
                "camera_id": camera_id,
                "return_mask": return_mask,
                "score_thresh": self.score_thresh,
            },
            timeout=self.timeout,
        )
        res["rtt_ms"] = round((time.monotonic() - t0) * 1000.0, 1)
        return res


class TargetManager:
    """负责目标候选确认、多目标消歧与跨帧身份关联（不在抓取中跳换目标）"""

    def __init__(self, sam_client: Sam3Client, min_score: float = 0.45, allow_best_candidate: bool = False):
        self.sam = sam_client
        self.min_score = min_score
        self.allow_best_candidate = allow_best_candidate

    @staticmethod
    def _color_match_ratio(bgr, bbox_xyxy, color_name: str) -> float:
        """计算 bbox 核心区域内符合目标颜色（blue/red/yellow）的像素比例，用于通用 toy 分割后的颜色过滤"""
        if not color_name or bgr is None:
            return 1.0
        h, w = bgr.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in bbox_xyxy]
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        # 取中心 80% 区域减少背景干扰
        cx1 = max(0, x1 + int(0.10 * bw))
        cy1 = max(0, y1 + int(0.10 * bh))
        cx2 = min(w, x2 - int(0.10 * bw))
        cy2 = min(h, y2 - int(0.10 * bh))
        if cx2 <= cx1 + 2 or cy2 <= cy1 + 2:
            return 0.0
        hsv = cv2.cvtColor(bgr[cy1:cy2, cx1:cx2], cv2.COLOR_BGR2HSV)
        H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        blue_r = float(((H >= 85) & (H <= 150) & (S >= 25) & (V >= 25) & (V <= 228)).mean())
        tiger_r = float(((H <= 16) & (S >= 120) & (V >= 175)).mean())
        yel_r = float(((H >= 18) & (H <= 44) & (S >= 45) & (V >= 120)).mean())
        if color_name == "blue":
            # 蓝色奶牛为深蓝+红/白花纹玩偶，排除纯亮黄小鸡与纯亮橙红老虎
            if yel_r > 0.20 or tiger_r > 0.55:
                return 0.0
            return blue_r if blue_r >= 0.020 else 0.0
        elif color_name == "red":
            # 红色老虎为高饱和亮橙红，不含蓝色斑纹
            if blue_r >= 0.025 or yel_r > 0.35:
                return 0.0
            return tiger_r if tiger_r >= 0.22 else 0.0
        elif color_name == "yellow":
            if blue_r >= 0.05 or tiger_r > 0.25:
                return 0.0
            return yel_r if yel_r >= 0.15 else 0.0
        else:
            return 1.0

    def detect_and_confirm(self, obs: ObservationSnapshot, sam_prompt: str, instruction: str,
                           relative_location: str, planner: QwenTaskPlanner,
                           target_color: str = "", task_type: str = "grasp",
                           save_overlay_path: str = ""):
        res = self.sam.segment(obs.head_bgr, sam_prompt, obs.task_id, obs.frame_id, "head_left")
        if not res.get("ok"):
            return None, res, "SAM3_ERROR"

        cands = [c for c in res.get("candidates", []) if c["score"] >= self.min_score]
        used_prompt = sam_prompt

        # Stage 2/3/4 姿态泛化兜底：细粒度短语未召回时，依次用 "toy" -> "object" + 广义颜色映射（蓝=奶牛/红=老虎/黄=小鸡），
        # 若玩偶躺倒/翻面连 SAM 3 "object" 也未召回，则直接用头部托盘区域纯 HSV 色块兜底，绝不误拒！
        if not cands and task_type == "grasp" and target_color:
            for broad_prompt, score_floor in (("toy", self.min_score), ("object", max(0.30, self.min_score - 0.10))):
                res2 = self.sam.segment(obs.head_bgr, broad_prompt, obs.task_id, obs.frame_id, "head_left")
                if res2.get("ok"):
                    filtered = []
                    for c in res2.get("candidates", []):
                        if c["score"] < score_floor:
                            continue
                        c_ratio = self._color_match_ratio(obs.head_bgr, c["bbox_xyxy"], target_color)
                        if c_ratio > 0.0:
                            c2 = dict(c)
                            c2["color_ratio"] = round(c_ratio, 3)
                            filtered.append(c2)
                    if filtered:
                        filtered.sort(key=lambda c: c["score"] * (0.5 + c["color_ratio"]), reverse=True)
                        cands = filtered
                        res = res2
                        used_prompt = f"{broad_prompt}+color({target_color})"
                        break
            if not cands and hsv_color_blob_candidates is not None:
                blob_cands = hsv_color_blob_candidates(obs.head_bgr, target_color, camera_id="head_left")
                if blob_cands:
                    cands = blob_cands
                    used_prompt = f"hsv_blob({target_color})"

        if not cands:
            return None, res, "TARGET_NOT_FOUND"

        if save_overlay_path and obs.head_bgr is not None:
            try:
                cv2.imwrite(save_overlay_path, draw_numbered_overlay(obs.head_bgr, cands))
            except Exception:
                pass

        chosen = None
        if len(cands) == 1:
            chosen = cands[0]
        else:
            # 多候选消歧：先尝试相对位置（left/right/center），再尝试 Qwen 编号画面确认
            if relative_location == "left":
                chosen = min(cands, key=lambda c: c["center_xy"][0])
            elif relative_location == "right":
                chosen = max(cands, key=lambda c: c["center_xy"][0])
            elif relative_location == "center":
                mid_x = 0.5 * res["image_width"]
                chosen = min(cands, key=lambda c: abs(c["center_xy"][0] - mid_x))
            elif planner.enabled:
                overlay = draw_numbered_overlay(obs.head_bgr, cands)
                dis = planner.disambiguate(instruction, overlay, cands)
                idx = dis.get("selected_index")
                if not dis.get("need_confirmation") and isinstance(idx, int) and 1 <= idx <= len(cands):
                    chosen = cands[idx - 1]
                else:
                    return None, res, f"AMBIGUOUS_MULTI_TARGET({len(cands)})"
            elif self.allow_best_candidate or (cands[0]["score"] - cands[1]["score"] >= 0.20):
                # 抓取任务默认选择离左侧夹爪最近的目标玩偶（画面偏左且偏下方近处：u 越小越靠左，v 越大越靠机器人）
                if task_type == "grasp":
                    w_img = max(1.0, float(res.get("image_width", 1280)))
                    h_img = max(1.0, float(res.get("image_height", 992)))
                    chosen = min(
                        cands,
                        key=lambda c: math.hypot(c["center_xy"][0] / w_img - 0.35, c["center_xy"][1] / h_img - 0.72),
                    )
                else:
                    chosen = cands[0]
            else:
                return None, res, f"AMBIGUOUS_MULTI_TARGET({len(cands)})"

        target = ConfirmedTarget(
            task_id=obs.task_id,
            task_epoch=obs.task_epoch,
            target_id=f"tgt-{uuid.uuid4().hex[:6]}",
            frame_id=obs.frame_id,
            sam_prompt=used_prompt,
            bbox_xyxy=chosen["bbox_xyxy"],
            center_xy=chosen["center_xy"],
            score=chosen["score"],
            area_ratio=chosen["area_ratio"],
            image_width=res["image_width"],
            image_height=res["image_height"],
            tracking_state="CONFIRMED",
            capture_mono=obs.capture_mono,
        )
        return target, res, "CONFIRMED"


# ============================================================
# 6. 多源抓取结果验证器（Section 11：夹爪 + 力矩 + SAM 3 视觉）
# ============================================================

class GraspVerifier:
    def __init__(self, sam_client: Sam3Client = None):
        self.sam = sam_client

    def evaluate(self, skill: dict, pre_target: ConfirmedTarget, pre_obs: ObservationSnapshot,
                 post_obs: ObservationSnapshot, use_sam: bool) -> dict:
        grip_mm = post_obs.gripper_mm
        df = math.sqrt(sum((a - b) ** 2 for a, b in zip(post_obs.wrist_force, pre_obs.wrist_force)))
        dt = math.sqrt(sum((a - b) ** 2 for a, b in zip(post_obs.wrist_torque, pre_obs.wrist_torque)))

        evidence = {
            "post_gripper_mm": round(grip_mm, 1),
            "wrist_df_n": round(df, 2),
            "wrist_dt_nm": round(dt, 3),
            "sam_post_state": "SKIPPED",
        }

        # PUT 放置任务验证：夹爪已打开（>= 75 mm）
        if skill["task_type"] == "put":
            if grip_mm >= 75.0:
                return {"status": "SUCCESS", "reason": "gripper opened over basket", "evidence": evidence}
            return {"status": "FAILED", "reason": f"gripper still closed ({grip_mm:.1f}mm)", "evidence": evidence}

        # GRASP 抓取任务多源证据验证（不因夹爪读数偏小就跳过 SAM 3 视觉复核！）：
        # 1) 夹爪开度：4..80mm 为常见软体玩偶夹持区间；>85mm 为未合爪
        if grip_mm > 85.0:
            return {"status": "FAILED", "reason": f"gripper did not close ({grip_mm:.1f}mm)", "evidence": evidence}

        grip_holding = (4.0 <= grip_mm <= 80.0)
        load_ok = (df >= 0.35) or (dt >= 0.03)
        evidence["grip_holding"] = grip_holding
        evidence["load_ok"] = load_ok

        # 2) SAM 3 双视角视觉复核（头部相机确认离桌 + 腕部相机确认玩偶在夹爪内）
        left_table_visual = None
        in_gripper_visual = False
        if use_sam and self.sam is not None and pre_target is not None:
            ver_prompt = "toy" if pre_target.sam_prompt.startswith("toy+color") else pre_target.sam_prompt
            target_color = str(skill.get("color", ""))

            # 2a. 头部相机：目标是否离开原始桌面 bbox
            if post_obs.head_bgr is not None:
                try:
                    res_h = self.sam.segment(
                        post_obs.head_bgr, ver_prompt,
                        post_obs.task_id, f"{post_obs.frame_id}_post_h", "head_left"
                    )
                    cands_h = res_h.get("candidates", [])
                    if target_color and ver_prompt == "toy":
                        cands_h = [
                            c for c in cands_h
                            if TargetManager._color_match_ratio(post_obs.head_bgr, c["bbox_xyxy"], target_color) >= 0.08
                        ]
                    if not cands_h:
                        evidence["sam_post_state"] = "OCCLUDED_OR_LIFTED"
                        left_table_visual = None
                    else:
                        best_iou = max(bbox_iou(pre_target.bbox_xyxy, c["bbox_xyxy"]) for c in cands_h)
                        best_dy = min(c["center_xy"][1] - pre_target.center_xy[1] for c in cands_h)
                        evidence["sam_post_max_iou"] = round(best_iou, 3)
                        evidence["sam_post_dy_px"] = round(best_dy, 1)
                        if best_iou < 0.35 or best_dy < -25.0:
                            evidence["sam_post_state"] = "MOVED_FROM_TABLE"
                            left_table_visual = True
                        else:
                            evidence["sam_post_state"] = "STILL_ON_TABLE"
                            left_table_visual = False
                except Exception as exc:
                    evidence["sam_post_state"] = f"SAM_HEAD_ERR:{exc}"

            # 2b. 左腕相机：直接检查夹爪前方/内部是否看得到目标玩偶（面积占比 >= 4%）
            if post_obs.left_bgr is not None:
                try:
                    res_w = self.sam.segment(
                        post_obs.left_bgr, ver_prompt,
                        post_obs.task_id, f"{post_obs.frame_id}_post_w", "left_hand"
                    )
                    cands_w = [c for c in res_w.get("candidates", []) if c["score"] >= 0.40]
                    if target_color and ver_prompt == "toy":
                        cands_w = [
                            c for c in cands_w
                            if TargetManager._color_match_ratio(post_obs.left_bgr, c["bbox_xyxy"], target_color) >= 0.08
                        ]
                    max_area = max((c["area_ratio"] for c in cands_w), default=0.0)
                    evidence["wrist_sam_max_area"] = round(max_area, 4)
                    if max_area >= 0.04:
                        in_gripper_visual = True
                        evidence["wrist_sam_state"] = "OBJECT_IN_GRIPPER"
                    else:
                        evidence["wrist_sam_state"] = "NO_OBJECT_IN_GRIPPER"
                except Exception as exc:
                    evidence["wrist_sam_state"] = f"SAM_WRIST_ERR:{exc}"

        # 3) 多源融合裁决
        if in_gripper_visual and (grip_holding or left_table_visual is True or load_ok):
            return {"status": "SUCCESS", "reason": "wrist SAM3 confirmed object in gripper", "evidence": evidence}
        if grip_holding and (left_table_visual is True or load_ok):
            return {"status": "SUCCESS", "reason": "gripper holding + head/load confirmed", "evidence": evidence}
        if grip_mm < 4.0 and (not in_gripper_visual):
            return {"status": "EMPTY_GRASP", "reason": f"gripper empty ({grip_mm:.1f}mm) & wrist SAM3 sees no object", "evidence": evidence}
        if left_table_visual is False and (not in_gripper_visual):
            return {"status": "EMPTY_GRASP", "reason": "target still at original table bbox", "evidence": evidence}
        if grip_holding or in_gripper_visual:
            return {"status": "UNKNOWN", "reason": "partial grasp evidence (manual check advised)", "evidence": evidence}
        return {"status": "FAILED", "reason": "insufficient grasp evidence", "evidence": evidence}


# ============================================================
# 7. Galbot G1 适配器 + π0.5 v2 受控执行器（保留原有观测与动作契约）
# ============================================================

class GalbotOrchestratorRunner:
    def __init__(self, args):
        self.args = args
        self.stop_flag = False
        self.robot = GalbotRobot()
        self.frame_counter = 0

    def read_observation(self, task_id: str, task_epoch: int) -> ObservationSnapshot:
        self.frame_counter += 1
        t_cap = time.monotonic()
        head_bgr = decode_bgr(self.robot.get_rgb_data(SensorType.HEAD_LEFT_CAMERA))
        left_bgr = decode_bgr(self.robot.get_rgb_data(SensorType.LEFT_ARM_CAMERA))
        right_bgr = decode_bgr(self.robot.get_rgb_data(SensorType.RIGHT_ARM_CAMERA))
        q_cur = [float(v) for v in self.robot.get_joint_positions(joint_groups=["left_arm"])]
        gs = self.robot.get_gripper_state("left_gripper")
        grip_mm = float(gs.width * 1000.0) if gs is not None else 100.0
        wf, wt = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
        try:
            fs = self.robot.get_force_sensor_data(GalbotOneFoxtrotSensor.LEFT_WRIST_FORCE, calibrated=False)
            if fs and fs.get("force") and fs.get("torque"):
                f, t = fs["force"], fs["torque"]
                wf = (float(f["x"]), float(f["y"]), float(f["z"]))
                wt = (float(t["x"]), float(t["y"]), float(t["z"]))
        except Exception:
            pass
        return ObservationSnapshot(
            task_id=task_id,
            task_epoch=task_epoch,
            frame_id=f"f{self.frame_counter:05d}",
            capture_mono=t_cap,
            head_bgr=head_bgr,
            left_bgr=left_bgr,
            right_bgr=right_bgr,
            left_arm_q=q_cur,
            gripper_mm=grip_mm,
            wrist_force=wf,
            wrist_torque=wt,
        )

    def reset_to_start_pose(self):
        q_chk = [float(v) for v in self.robot.get_joint_positions(joint_groups=["left_arm"])]
        if max(abs(a - b) for a, b in zip(q_chk, START_Q)) > 0.25:
            print("[PRECHECK] Arm away from START_Q -> lifting off tray safely before returning to START_Q...", flush=True)
            st_r = self.safe_lift_retreat_and_return(
                lift_m=0.04, collinear_y_m=0.22, post_collinear_lift_m=0.12, open_gripper_after_lift=True
            )
        else:
            print("[PRECHECK] Opening left_gripper (100mm) & aligning START_Q...", flush=True)
            self.robot.set_gripper_command("left_gripper", START_GRIP_M, 0.08, 15.0, False)
            time.sleep(0.45)
            st_r = self.robot.set_joint_positions(START_Q, ["left_arm"], [], True, 0.25, 12.0)
        if st_r != ControlStatus.SUCCESS:
            raise RuntimeError(f"Reset to START_Q failed: {st_r}")
        time.sleep(0.35)

    def safe_lift_retreat_and_return(self, lift_m: float = 0.04, collinear_y_m: float = 0.22,
                                     post_collinear_lift_m: float = 0.12, open_gripper_after_lift: bool = False):
        """
        全场景防划伤托盘 & 防限位四段式安全回退路径（抓成功与抓失败复位均强制走此路径！）：
          1) 先缓慢垂直抬高 4 cm 脱离托盘（失败复位时抬离后再开爪）；
          2) 保持该高度向左侧缓慢平移至与左小臂共线（y -> +0.22 m，解除跨体扭转防限位）；
          3) 共线后再垂直抬高 12 cm 进入高空安全区，彻底杜绝回 START_Q 时下压划伤托盘；
          4) 以柔和速度（0.25 rad/s）缓慢回拢至 START_Q。
        """
        if LeftArmKinematics is not None and URDF_PATH:
            try:
                kin = LeftArmKinematics(URDF_PATH, gripper_tip_z=0.135)
                T_ee_live, _, _ = kin.anchor_from_live_robot(self.robot)
                T_tip = T_ee_live @ kin.T_ee_tip
                p0 = T_tip[:3, 3].copy()
                R0 = T_tip[:3, :3].copy()
                q_cur = [float(v) for v in self.robot.get_joint_positions(joint_groups=["left_arm"])]

                # 1) 缓慢抬高 4 cm 脱离托盘
                z_lifted = min(1.18, p0[2] + lift_m)
                p_up = np.array([p0[0], p0[1], z_lifted], dtype=np.float64)
                q_up, perr, _ = kin.solve_ik_tip(p_up, R0, q_cur, max_iter=70, rot_weight=0.12)
                if perr <= 0.035:
                    print(f"  [SAFE RETREAT 1/4] Slow lift (+{lift_m*100:.1f}cm) -> z={z_lifted:.3f}m (ik_err={perr*1000:.1f}mm)", flush=True)
                    self.robot.set_joint_positions(q_up, ["left_arm"], [], True, 0.20, 8.0)
                    q_cur = q_up
                    time.sleep(0.15)

                if open_gripper_after_lift:
                    self.robot.set_gripper_command("left_gripper", START_GRIP_M, 0.08, 15.0, False)
                    time.sleep(0.35)

                # 2) 向左侧缓慢平移到与左臂共线（y -> +0.22 m）
                y_cur = p0[1]
                if p0[1] < collinear_y_m - 0.015:
                    for frac in (0.5, 1.0):
                        y_tgt = p0[1] + (collinear_y_m - p0[1]) * frac
                        p_left = np.array([p0[0], y_tgt, z_lifted], dtype=np.float64)
                        q_l, lerr, _ = kin.solve_ik_tip(p_left, R0, q_cur, max_iter=70, rot_weight=0.12)
                        if lerr <= 0.035:
                            print(f"  [SAFE RETREAT 2/4] Slow shift LEFT to collinear -> y={y_tgt:+.3f}m (ik_err={lerr*1000:.1f}mm)", flush=True)
                            self.robot.set_joint_positions(q_l, ["left_arm"], [], True, 0.22, 8.0)
                            q_cur = q_l
                            y_cur = y_tgt
                            time.sleep(0.12)
                        else:
                            break
                else:
                    print(f"  [SAFE RETREAT 2/4] Already collinear with left arm (y={p0[1]:+.3f}m)", flush=True)

                # 3) 共线后再垂直抬高 12 cm 进入高空安全区，彻底防回拢弧线下压托盘
                z_high = min(1.22, z_lifted + post_collinear_lift_m)
                if z_high > z_lifted + 0.02:
                    p_hi = np.array([max(0.28, p0[0] - 0.06), y_cur, z_high], dtype=np.float64)
                    q_hi, herr, _ = kin.solve_ik_tip(p_hi, R0, q_cur, max_iter=70, rot_weight=0.10)
                    if herr <= 0.040:
                        print(f"  [SAFE RETREAT 3/4] High clearance lift -> z={z_high:.3f}m (ik_err={herr*1000:.1f}mm)", flush=True)
                        self.robot.set_joint_positions(q_hi, ["left_arm"], [], True, 0.24, 8.0)
                        time.sleep(0.15)
            except Exception as exc:
                print(f"  [SAFE RETREAT] IK lift/shift warning ({exc}), continuing slowly to START_Q", flush=True)
                if open_gripper_after_lift:
                    self.robot.set_gripper_command("left_gripper", START_GRIP_M, 0.08, 15.0, False)
                    time.sleep(0.35)

        print("  [SAFE RETREAT 4/4] Slowly returning to START_Q (0.25 rad/s)...", flush=True)
        return self.robot.set_joint_positions(START_Q, ["left_arm"], [], True, 0.25, 14.0)

    def run_pi05_loop(self, task_id: str, task_epoch: int, skill: dict, pi05_url: str,
                      is_live: bool, duration_s: float) -> dict:
        """与 pi05_robot_client.py v2 完全一致的高频闭环执行器（原始 RGB 零污染）"""
        args = self.args
        prompt = skill["pi05_prompt"]
        max_speed = max(0.10, min(float(args.speed), 1.00))
        grip_force = max(8.0, min(float(args.grip_force), 40.0))
        alpha = max(0.10, min(float(args.ensemble_alpha), 1.0))

        init_obs = self.read_observation(task_id, task_epoch)
        init_closed_th = 75.0 if skill["task_type"] == "put" else 40.0
        grip_is_closed = bool(init_obs.gripper_mm < init_closed_th)
        micro_align_done = False
        prev_tail_q = None
        K_wrist = self.robot.get_camera_intrinsic(SensorType.LEFT_ARM_CAMERA)["K"]
        kin_align = LeftArmKinematics(URDF_PATH, gripper_tip_z=0.135) if (LeftArmKinematics and URDF_PATH) else None

        t0 = time.monotonic()
        cycles = 0
        gpu_ms_list, rtt_ms_list = [], []
        guard_stops = 0
        prox_hits = 0

        while not self.stop_flag:
            now = time.monotonic()
            if duration_s > 0 and (now - t0) >= duration_s:
                break

            obs = self.read_observation(task_id, task_epoch)
            if obs.head_bgr is None or obs.left_bgr is None or obs.right_bgr is None:
                time.sleep(0.03)
                continue
            if obs.age_ms() > args.max_obs_age_ms:
                print(f"[SAFE_GATE] Observation stale ({obs.age_ms():.0f}ms > {args.max_obs_age_ms}ms), skip", flush=True)
                continue

            # 核心不变量：仅传入原始 RGB 的 224x224 letterbox 与 8 维原生状态，绝不混入 SAM mask/bbox
            t_req = time.monotonic()
            res = http_post_json(
                f"{pi05_url.rstrip('/')}/infer",
                {
                    "base": encode_pi05_letterbox_224_b64(obs.head_bgr),
                    "left": encode_pi05_letterbox_224_b64(obs.left_bgr),
                    "right": encode_pi05_letterbox_224_b64(obs.right_bgr),
                    "state": obs.left_arm_q + [obs.gripper_mm],
                    "prompt": prompt,
                },
                timeout=10.0,
            )
            rtt_ms = (time.monotonic() - t_req) * 1000.0
            if not res.get("ok"):
                print(f"[PI05_ERR] {res.get('error')}", flush=True)
                return {"outcome": "SAFE_STOP", "reason": f"pi05_err:{res.get('error')}", "cycles": cycles}

            actions = res["actions"]
            inf_ms = float(res["inference_ms"])
            gpu_ms_list.append(inf_ms)
            rtt_ms_list.append(rtt_ms)
            cycles += 1

            # 动作维度与有限性校验（Section 12）
            if not actions or len(actions[0]) != 8 or not np.all(np.isfinite(actions)):
                return {"outcome": "SAFE_STOP", "reason": "non_finite_or_bad_dim_action", "cycles": cycles}

            n_exec = min(args.exec_steps, len(actions))
            first_max = max(abs(a - b) for a, b in zip(actions[0][:7], obs.left_arm_q))
            in_limits = all(
                all((lo - 0.12) <= row[j] <= (hi + 0.12) for j, (lo, hi) in enumerate(LEFT_ARM_LIMITS))
                for row in actions[:n_exec]
            )
            grips = [row[7] for row in actions[:n_exec]]
            target_color = str(skill.get("color", ""))
            if (
                skill["task_type"] == "grasp"
                and args.prox_grasp_cm > 0.1
                and check_wrist_proximity_grasp is not None
            ):
                is_prox_tgt, z_d405, prox_cr = check_wrist_proximity_grasp(
                    self.robot, obs.left_bgr, target_color,
                    prox_max_m=args.prox_grasp_cm / 100.0, prox_min_m=0.065,
                )
                if cycles >= 5 and first_max <= 0.085 and is_prox_tgt:
                    prox_hits += 1
                else:
                    prox_hits = 0
                d405_str = f" d405={z_d405*100:4.1f}cm" if z_d405 < 1.0 else " d405=N/A"
            else:
                is_prox_tgt, z_d405, prox_cr = False, 9.99, 0.0
                d405_str = ""
            print(
                f"  [{now - t0:5.1f}s] ep={task_epoch} #{cycles:3d} gpu={inf_ms:5.1f}ms rtt={rtt_ms:5.1f}ms | "
                f"first_max={first_max:.3f}rad in_lim={in_limits} grip={obs.gripper_mm:5.1f}mm "
                f"pred=[{min(grips):5.1f},{max(grips):5.1f}]{d405_str}",
                flush=True,
            )

            if not is_live:
                time.sleep(0.2)
                continue

            # D405 夹爪近距传感器辅助合爪：当目标玩偶已近在指尖且手臂悬停稳定，主动触发微调与尝试夹取
            if (
                skill["task_type"] == "grasp"
                and (not grip_is_closed)
                and args.prox_grasp_cm > 0.1
                and prox_hits >= args.prox_hits
            ):
                print(
                    f"  -> [D405 PROXIMITY] 目标玩偶已逼近夹爪 (z={z_d405*100:.1f}cm, color={prox_cr:.3f}, hits={prox_hits}) -> 辅助触发微调与尝试夹取！",
                    flush=True,
                )
                if (
                    (not micro_align_done)
                    and args.ablation in ("B", "D")
                    and args.micro_max_cm > 0.1
                    and run_wrist_micro_align is not None
                    and kin_align is not None
                ):
                    micro_align_done = True
                    tdx, tdy = run_wrist_micro_align(
                        self.robot, kin_align, K_wrist, args.sam3_url,
                        skill["default_sam_prompt"], target_color,
                        max_shift_m=args.micro_max_cm / 100.0, max_iters=2, tol_mm=8.0,
                    )
                    print(f"  -> [D405 PROXIMITY] Micro-align applied: dx={tdx*1000:+.1f}mm dy={tdy*1000:+.1f}mm", flush=True)
                self.robot.set_gripper_command("left_gripper", 0.0, 0.08, grip_force, False)
                grip_is_closed = True
                if not self.stop_flag and wait_gripper_settled is not None:
                    w_mm = wait_gripper_settled(self.robot, min_wait_s=args.grip_close_settle, max_wait_s=args.grip_close_settle + 0.50)
                else:
                    time.sleep(args.grip_close_settle)
                    gs_chk = self.robot.get_gripper_state("left_gripper")
                    w_mm = float(gs_chk.width * 1000.0) if gs_chk is not None else 0.0
                print(
                    f"  -> [GRIP CHECK] settled width={w_mm:.1f}mm "
                    f"(success range [{args.grip_success_min_mm:.1f}, {args.grip_success_max_mm:.1f}]mm)",
                    flush=True,
                )
                outcome = "GRASPED_EARLY" if (args.grip_success_min_mm <= w_mm <= args.grip_success_max_mm) else "EMPTY_GRASP_EARLY"
                return {
                    "outcome": outcome,
                    "gripper_mm": round(w_mm, 1),
                    "cycles": cycles,
                    "avg_gpu_ms": round(sum(gpu_ms_list) / max(1, len(gpu_ms_list)), 1),
                    "avg_rtt_ms": round(sum(rtt_ms_list) / max(1, len(rtt_ms_list)), 1),
                }

            if not in_limits or first_max > args.max_step_rad:
                guard_stops += 1
                prev_tail_q = None
                print(
                    f"  [GUARD_SKIP] in_lim={in_limits} first_max={first_max:.3f}rad (count={guard_stops})",
                    flush=True,
                )
                if guard_stops >= 3:
                    return {"outcome": "SAFE_STOP", "reason": "repeated_action_guard_stop", "cycles": cycles}
                time.sleep(0.08)
                continue
            guard_stops = 0

            # 时序集成平滑（仅平滑 7 关节，夹爪保留原预测时序）
            exec_q_list = []
            for k in range(len(actions)):
                new_q = [float(actions[k][j]) for j in range(7)]
                if prev_tail_q is not None and k < len(prev_tail_q) and alpha < 1.0:
                    blended = [alpha * new_q[j] + (1.0 - alpha) * prev_tail_q[k][j] for j in range(7)]
                    exec_q_list.append(clamp_q(blended))
                else:
                    exec_q_list.append(clamp_q(new_q))

            executed_steps = 0
            for k in range(n_exec):
                if self.stop_flag:
                    break
                t_step = time.monotonic()
                tgt_q = exec_q_list[k]
                st_m = self.robot.set_joint_positions(tgt_q, ["left_arm"], [], False, max_speed, 5.0)
                if st_m != ControlStatus.SUCCESS:
                    return {"outcome": "SAFE_STOP", "reason": f"controller_status:{st_m}", "cycles": cycles}

                pred_grip = float(actions[k][7])
                if (not grip_is_closed) and (pred_grip < args.grip_close_thresh):
                    # 严格到位门控：先等手臂追到目标深度（<= 0.04 rad），绝不在半空提前合爪
                    t_g0 = time.monotonic()
                    while not self.stop_flag and (time.monotonic() - t_g0) < args.grip_gate_timeout:
                        q_now = [float(v) for v in self.robot.get_joint_positions(joint_groups=["left_arm"])]
                        if max(abs(a - b) for a, b in zip(tgt_q, q_now)) <= args.grip_gate_rad:
                            break
                        self.robot.set_joint_positions(tgt_q, ["left_arm"], [], False, max_speed, 5.0)
                        time.sleep(0.025)

                    # 头部+腕部联合定位：临合爪前调用左腕相机 SAM 3 + D405 深度做受限水平居中微调
                    if (
                        skill["task_type"] == "grasp"
                        and (not micro_align_done)
                        and args.ablation in ("B", "D")
                        and args.micro_max_cm > 0.1
                        and run_wrist_micro_align is not None
                        and kin_align is not None
                    ):
                        micro_align_done = True
                        print("  -> [HEAD+WRIST SAM3] Running Wrist SAM3+D405 horizontal micro-alignment...", flush=True)
                        tdx, tdy = run_wrist_micro_align(
                            self.robot, kin_align, K_wrist, args.sam3_url,
                            skill["default_sam_prompt"], str(skill.get("color", "")),
                            max_shift_m=args.micro_max_cm / 100.0, max_iters=2, tol_mm=8.0,
                        )
                        print(f"  -> [HEAD+WRIST SAM3] Applied dx={tdx*1000:+.1f}mm dy={tdy*1000:+.1f}mm", flush=True)

                    self.robot.set_gripper_command("left_gripper", 0.0, 0.08, grip_force, False)
                    grip_is_closed = True
                    # 抓取任务：等待夹爪物理完全停稳（>=1.40s），再按真实间距判断是否夹到（消除 32mm 中途误判！）
                    if skill["task_type"] == "grasp":
                        if not self.stop_flag:
                            if wait_gripper_settled is not None:
                                w_mm = wait_gripper_settled(self.robot, min_wait_s=args.grip_close_settle, max_wait_s=args.grip_close_settle + 0.50)
                            else:
                                time.sleep(args.grip_close_settle)
                                gs_chk = self.robot.get_gripper_state("left_gripper")
                                w_mm = float(gs_chk.width * 1000.0) if gs_chk is not None else 0.0
                        else:
                            w_mm = 0.0
                        print(
                            f"  -> [GRIP CHECK] settled width={w_mm:.1f}mm "
                            f"(success range [{args.grip_success_min_mm:.1f}, {args.grip_success_max_mm:.1f}]mm)",
                            flush=True,
                        )
                        if args.grip_success_min_mm <= w_mm <= args.grip_success_max_mm:
                            return {
                                "outcome": "GRASPED_EARLY",
                                "gripper_mm": round(w_mm, 1),
                                "cycles": cycles,
                                "avg_gpu_ms": round(sum(gpu_ms_list) / max(1, len(gpu_ms_list)), 1),
                                "avg_rtt_ms": round(sum(rtt_ms_list) / max(1, len(rtt_ms_list)), 1),
                            }
                        return {
                            "outcome": "EMPTY_GRASP_EARLY",
                            "gripper_mm": round(w_mm, 1),
                            "cycles": cycles,
                            "avg_gpu_ms": round(sum(gpu_ms_list) / max(1, len(gpu_ms_list)), 1),
                            "avg_rtt_ms": round(sum(rtt_ms_list) / max(1, len(rtt_ms_list)), 1),
                        }
                    if args.grip_close_dwell > 0 and not self.stop_flag:
                        time.sleep(args.grip_close_dwell)
                    executed_steps = k + 1
                    prev_tail_q = None
                    break
                elif grip_is_closed and (pred_grip > args.grip_open_thresh):
                    t_g0 = time.monotonic()
                    while not self.stop_flag and (time.monotonic() - t_g0) < args.grip_gate_timeout:
                        q_now = [float(v) for v in self.robot.get_joint_positions(joint_groups=["left_arm"])]
                        if max(abs(a - b) for a, b in zip(tgt_q, q_now)) <= args.grip_gate_rad:
                            break
                        self.robot.set_joint_positions(tgt_q, ["left_arm"], [], False, max_speed, 5.0)
                        time.sleep(0.025)
                    self.robot.set_gripper_command("left_gripper", 0.10, 0.08, 15.0, False)
                    grip_is_closed = False
                    if not self.stop_flag:
                        time.sleep(0.25)
                    executed_steps = k + 1
                    prev_tail_q = None
                    break

                executed_steps = k + 1
                remain = args.step_dt - (time.monotonic() - t_step)
                if remain > 0.002:
                    time.sleep(remain)

            prev_tail_q = exec_q_list[n_exec:] if (executed_steps == n_exec and n_exec < len(exec_q_list)) else None

        return {
            "outcome": "COMPLETED",
            "cycles": cycles,
            "avg_gpu_ms": round(sum(gpu_ms_list) / max(1, len(gpu_ms_list)), 1),
            "avg_rtt_ms": round(sum(rtt_ms_list) / max(1, len(rtt_ms_list)), 1),
        }

    def execute_episode(self, instruction: str):
        args = self.args
        is_live = bool(args.live)
        use_sam = args.ablation in ("B", "D")
        use_qwen = (args.ablation in ("C", "D")) and (not args.no_qwen)

        task_id = f"task-{uuid.uuid4().hex[:8]}"
        task_epoch = 1
        t_ep0 = time.monotonic()

        telemetry = {
            "task_id": task_id,
            "instruction": instruction,
            "ablation": args.ablation,
            "mode": "LIVE" if is_live else "DRY_RUN",
            "attempts": [],
            "final_status": "IDLE",
        }

        sam_client = Sam3Client(args.sam3_url, score_thresh=args.sam_score_th) if use_sam else None
        target_mgr = TargetManager(sam_client, min_score=args.sam_min_confirm, allow_best_candidate=args.allow_best_candidate) if use_sam else None
        planner = QwenTaskPlanner(args.qwen_url, args.qwen_model, enabled=use_qwen)
        verifier = GraspVerifier(sam_client=sam_client)

        print(
            f"=== [{task_id}] ABLATION={args.ablation} MODE={'LIVE' if is_live else 'DRY_RUN'} "
            f"SAM3={use_sam} QWEN={use_qwen} ===",
            flush=True,
        )
        print(f"[STATE: IDLE -> PLAN] instruction={instruction!r}", flush=True)

        # ---- 1. PRE-SERVICE HEALTH CHECKS ----
        if use_sam:
            sh = sam_client.health()
            print(f"[SAM3 OK] {sh.get('model')} on {sh.get('device')} peak={sh.get('peak_vram_mib')} MiB", flush=True)

        scene_obs = self.read_observation(task_id, task_epoch)
        if scene_obs.head_bgr is None:
            telemetry["final_status"] = "SAFE_STOP"
            telemetry["reason"] = "camera_head_left_unavailable"
            return telemetry

        # ---- 2. PLAN (Qwen / 白名单解析) ----
        plan = planner.plan(instruction, head_bgr=scene_obs.head_bgr if use_qwen else None)
        skill_id = str(plan.get("skill_id", ""))
        skill = SKILL_REGISTRY.get(skill_id)
        telemetry["plan"] = plan
        print(
            f"[PLAN] source={plan.get('planner_source')} skill_id={skill_id!r} "
            f"sam_prompt={plan.get('sam_prompt')!r} need_confirm={plan.get('need_confirmation')}",
            flush=True,
        )
        if plan.get("need_confirmation") or not skill or not (skill.get("enabled") and skill.get("verified")):
            telemetry["final_status"] = "NEED_CONFIRMATION"
            telemetry["reason"] = plan.get("reason", "unverified_or_ambiguous_skill")
            print(f"[STATE: NEED_CONFIRMATION] {telemetry['reason']}", flush=True)
            return telemetry

        pi05_url = args.pi05_url.strip() or skill["default_pi05_url"]
        ph = http_get_json(f"{pi05_url.rstrip('/')}/health", timeout=5.0)
        print(f"[PI05 OK] {ph.get('name')} step={ph.get('step')} url={pi05_url}", flush=True)

        # ---- 3. 有限重试闭环（DETECT -> CONFIRM -> PRECHECK -> EXECUTE -> VERIFY -> RECOVERY）----
        max_attempts = 1 + (max(0, int(args.max_retries)) if is_live else 0)
        for attempt in range(1, max_attempts + 1):
            if self.stop_flag:
                telemetry["final_status"] = "CANCELLED"
                break
            task_epoch = attempt
            att_rec = {"attempt": attempt, "task_epoch": task_epoch}

            # 3a. PRECHECK & RESET（抓取任务需先开爪回起始姿态，再做 SAM 3 检测，确保桌面无手臂遮挡）
            if is_live:
                bms = self.robot.get_bms_information()
                if bms.get("charging_status") is not False:
                    telemetry["final_status"] = "SAFE_STOP"
                    telemetry["reason"] = "robot_is_charging"
                    return telemetry
                st_c = self.robot.start_controller("left_arm")
                if st_c != ControlStatus.SUCCESS:
                    telemetry["final_status"] = "SAFE_STOP"
                    telemetry["reason"] = f"start_controller_failed:{st_c}"
                    return telemetry
                if skill["requires_reset"] and (args.reset or attempt > 1):
                    self.reset_to_start_pose()

            pre_obs = self.read_observation(task_id, task_epoch)

            # 3b. DETECT & CONFIRM (SAM 3)
            confirmed_target = None
            if use_sam:
                sam_prompt = (plan.get("sam_prompt") or skill["default_sam_prompt"]).strip()
                print(f"[STATE: DETECT -> CONFIRM] SAM3 prompt={sam_prompt!r}", flush=True)
                confirmed_target, sam_res, conf_status = target_mgr.detect_and_confirm(
                    pre_obs,
                    sam_prompt=sam_prompt,
                    instruction=instruction,
                    relative_location=str(plan.get("relative_location", "")),
                    planner=planner,
                    target_color=str(skill.get("color", "")),
                    task_type=str(skill.get("task_type", "grasp")),
                    save_overlay_path=args.save_overlay,
                )
                att_rec["sam_detect_ms"] = sam_res.get("inference_ms")
                att_rec["sam_rtt_ms"] = sam_res.get("rtt_ms")
                att_rec["sam_status"] = conf_status
                if confirmed_target is None:
                    print(f"[CONFIRM BLOCKED] {conf_status} — 拒绝启动抓取！", flush=True)
                    telemetry["attempts"].append(att_rec)
                    telemetry["final_status"] = "NEED_CONFIRMATION" if "AMBIGUOUS" in conf_status else "TARGET_NOT_FOUND"
                    telemetry["reason"] = conf_status
                    return telemetry
                att_rec["target"] = {
                    "target_id": confirmed_target.target_id,
                    "bbox_xyxy": confirmed_target.bbox_xyxy,
                    "score": confirmed_target.score,
                }
                print(
                    f"[TARGET CONFIRMED] id={confirmed_target.target_id} score={confirmed_target.score:.3f} "
                    f"bbox={confirmed_target.bbox_xyxy} (sam={sam_res.get('inference_ms')}ms)",
                    flush=True,
                )

            # 3c. INFER & EXECUTE (π0.5)
            print(f"[STATE: INFER -> EXECUTE] attempt={attempt}/{max_attempts} prompt={skill['pi05_prompt']!r}", flush=True)
            exec_res = self.run_pi05_loop(
                task_id=task_id,
                task_epoch=task_epoch,
                skill=skill,
                pi05_url=pi05_url,
                is_live=is_live,
                duration_s=args.duration if is_live else min(args.duration, 5.0),
            )
            att_rec["exec"] = exec_res
            if exec_res["outcome"] == "SAFE_STOP":
                # Section 11.2: 安全停止禁止自动重试！
                telemetry["attempts"].append(att_rec)
                telemetry["final_status"] = "SAFE_STOP"
                telemetry["reason"] = exec_res.get("reason", "safe_stop")
                print(f"[STATE: SAFE_STOP] {telemetry['reason']} (禁止自动重试)", flush=True)
                return telemetry

            if not is_live:
                att_rec["verify"] = {"status": "DRY_RUN_OK", "reason": "dry_run_no_motion"}
                telemetry["attempts"].append(att_rec)
                telemetry["final_status"] = "DRY_RUN_OK"
                return telemetry

            # 3d. 抓取任务快速结果处理：
            #     - GRASPED_EARLY：夹爪间距确认已抓到 -> 无需等 25s，保持夹爪闭合不松开，左臂直接平稳回到 START_Q 并保持！
            #     - EMPTY_GRASP_EARLY：夹爪空夹到底 -> 立即跳入下一轮重复夹取！
            if skill["task_type"] == "grasp" and exec_res["outcome"] == "GRASPED_EARLY":
                print("[STATE: VERIFY -> SAFE_RETREAT] 夹爪确认已夹住玩偶！先缓慢抬高 4cm -> 向左共线 -> 高空抬离 -> 缓慢回 START_Q...", flush=True)
                st_ret = self.safe_lift_retreat_and_return(
                    lift_m=0.04, collinear_y_m=0.22, post_collinear_lift_m=0.12, open_gripper_after_lift=False
                )
                time.sleep(0.25)
                post_obs = self.read_observation(task_id, task_epoch)
                w_final = post_obs.gripper_mm
                print(f"[RETURN_START_Q] status={st_ret} | 最终夹爪间距={w_final:.1f}mm（保持闭合不松开）", flush=True)
                if args.grip_success_min_mm <= w_final <= args.grip_success_max_mm:
                    ver = {"status": "SUCCESS", "reason": f"gripper confirmed ({w_final:.1f}mm) & held at START_Q", "evidence": {"post_gripper_mm": round(w_final, 1)}}
                else:
                    ver = {"status": "EMPTY_GRASP", "reason": f"dropped during return to START_Q ({w_final:.1f}mm)", "evidence": {"post_gripper_mm": round(w_final, 1)}}
                att_rec["verify"] = ver
                telemetry["attempts"].append(att_rec)
                print(f"[VERIFY] status={ver['status']} reason={ver['reason']}", flush=True)
                if ver["status"] == "SUCCESS":
                    telemetry["final_status"] = "SUCCESS"
                    telemetry["total_s"] = round(time.monotonic() - t_ep0, 2)
                    return telemetry
            elif skill["task_type"] == "grasp" and exec_res["outcome"] == "EMPTY_GRASP_EARLY":
                ver = {"status": "EMPTY_GRASP", "reason": f"early gripper check failed ({exec_res.get('gripper_mm')}mm)", "evidence": {"post_gripper_mm": exec_res.get("gripper_mm")}}
                att_rec["verify"] = ver
                telemetry["attempts"].append(att_rec)
                print(f"[VERIFY] status=EMPTY_GRASP reason={ver['reason']}", flush=True)
            else:
                print("[STATE: VERIFY] Evaluating gripper + wrist load + SAM 3 visual evidence...", flush=True)
                time.sleep(0.3)
                post_obs = self.read_observation(task_id, task_epoch)
                ver = verifier.evaluate(skill, confirmed_target, pre_obs, post_obs, use_sam=use_sam)
                att_rec["verify"] = ver
                telemetry["attempts"].append(att_rec)
                print(f"[VERIFY] status={ver['status']} reason={ver['reason']} evidence={ver['evidence']}", flush=True)
                if ver["status"] == "SUCCESS":
                    telemetry["final_status"] = "SUCCESS"
                    telemetry["total_s"] = round(time.monotonic() - t_ep0, 2)
                    return telemetry

            if attempt < max_attempts and ver["status"] in ("EMPTY_GRASP", "FAILED"):
                print(f"[STATE: RECOVERY] 可恢复失败 ({ver['status']})，准备第 {attempt + 1} 次受限重试...", flush=True)
                continue

            telemetry["final_status"] = ver["status"]
            telemetry["reason"] = ver["reason"]
            break

        telemetry["total_s"] = round(time.monotonic() - t_ep0, 2)
        return telemetry

    def run(self):
        def _on_sig(signum, frame):
            self.stop_flag = True

        signal.signal(signal.SIGINT, _on_sig)
        signal.signal(signal.SIGTERM, _on_sig)

        assert self.robot.init({
            SensorType.HEAD_LEFT_CAMERA,
            SensorType.LEFT_ARM_CAMERA,
            SensorType.LEFT_ARM_DEPTH_CAMERA,
            SensorType.RIGHT_ARM_CAMERA,
        }), "GalbotRobot init failed"
        try:
            time.sleep(2.0)
            bms = self.robot.get_bms_information()
            print(f"BMS: charging={bms.get('charging_status')} soc={bms.get('battery_level'):.1f}%", flush=True)
            telemetry = self.execute_episode(self.args.instruction)
            print(f"\n=== EPISODE RESULT: {telemetry['final_status']} ===", flush=True)
            if self.args.log_dir:
                os.makedirs(self.args.log_dir, exist_ok=True)
                log_path = os.path.join(self.args.log_dir, f"{time.strftime('%Y%m%d')}_episodes.jsonl")
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(telemetry, ensure_ascii=False) + "\n")
                print(f"[LOG] Saved telemetry -> {log_path}", flush=True)
        finally:
            self.robot.request_shutdown()
            self.robot.wait_for_shutdown()
            self.robot.destroy()


def main():
    parser = argparse.ArgumentParser(description="Galbot G1 + SAM 3 + Qwen + π0.5 自主抓取调度系统 (Scheme A)")
    parser.add_argument("--instruction", default="抓蓝色奶牛", help="自然语言任务指令（如 '帮我抓左边的蓝色奶牛' / '抓红色老虎' / '放进篮子'）")
    parser.add_argument("--ablation", choices=["A", "B", "C", "D"], default="D",
                        help="消融模式：A=纯π0.5, B=SAM3+π0.5, C=Qwen+π0.5, D=SAM3+Qwen+π0.5(默认)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="只读分析与推理验证，不下发真机运动（默认）")
    mode.add_argument("--live", action="store_true", help="受控真机闭环执行")

    # 外部服务地址
    parser.add_argument("--sam3-url", default="http://192.168.31.37:8001", help="SAM 3 服务地址（GPU 0）")
    parser.add_argument("--qwen-url", default="http://192.168.31.37:8002/v1", help="Qwen OpenAI 兼容服务地址")
    parser.add_argument("--qwen-model", default="Qwen/Qwen2.5-VL-32B-Instruct-AWQ", help="Qwen 模型名称")
    parser.add_argument("--no-qwen", action="store_true", help="跳过 Qwen HTTP 调用，使用白名单规则解析")
    parser.add_argument("--pi05-url", default="", help="显式指定 π0.5 服务地址（默认按技能白名单自动路由，抓取默认 8105）")

    # SAM 3 阈值
    parser.add_argument("--sam-score-th", type=float, default=0.35, help="SAM 3 候选返回最低分")
    parser.add_argument("--sam-min-confirm", type=float, default=0.45, help="目标锁定最低置信度")
    parser.add_argument("--allow-best-candidate", action="store_true", help="同色多实例且未指定位置/未开Qwen时自动锁定主候选（适合托盘多只同类玩偶测试）")
    parser.add_argument("--save-overlay", default="/tmp/sam3_candidates_overlay.jpg", help="保存 SAM 3 候选标注调试图（绝不传入 π0.5）")

    # π0.5 v2 执行与安全护栏参数
    parser.add_argument("--speed", type=float, default=0.70, help="左臂最大速度 rad/s（默认 0.70）")
    parser.add_argument("--max-step-rad", type=float, default=0.40, help="单步最大跳变护栏 rad（默认 0.40）")
    parser.add_argument("--exec-steps", type=int, default=10, help="每块执行步数（30Hz 下 10 步 = 0.33s）")
    parser.add_argument("--step-dt", type=float, default=0.033, help="步进间隔 s（默认 0.033s）")
    parser.add_argument("--duration", type=float, default=25.0, help="单次尝试最大时长 s（默认 25s）")
    parser.add_argument("--ensemble-alpha", type=float, default=0.65, help="时序集成权重（默认 0.65）")
    parser.add_argument("--grip-close-thresh", type=float, default=25.0, help="合爪阈值（默认 25，避免过渡帧提前合爪）")
    parser.add_argument("--grip-open-thresh", type=float, default=70.0, help="开爪阈值（默认 70）")
    parser.add_argument("--grip-force", type=float, default=22.0, help="夹紧力度 N（默认 22N）")
    parser.add_argument("--grip-gate-rad", type=float, default=0.04, help="合爪/松爪到位门控误差 rad（默认 0.04）")
    parser.add_argument("--grip-gate-timeout", type=float, default=0.55, help="到位门控超时 s（默认 0.55s）")
    parser.add_argument("--grip-close-dwell", type=float, default=0.35, help="非抓取任务合爪停顿 s（默认 0.35s）")
    parser.add_argument("--grip-close-settle", type=float, default=1.40, help="抓取合爪后等待物理完全闭合停稳再测间距 s（默认 1.40s）")
    parser.add_argument("--grip-success-min-mm", type=float, default=6.0, help="夹取成功判定最小夹爪间距 mm（默认 6.0）")
    parser.add_argument("--grip-success-max-mm", type=float, default=82.0, help="夹取成功判定最大夹爪间距 mm（默认 82.0）")
    parser.add_argument("--prox-grasp-cm", type=float, default=17.5, help="D405 腕部传感器近距辅助合爪阈值 cm（默认 17.5，0=关闭）")
    parser.add_argument("--prox-hits", type=int, default=2, help="D405 近距连续确认帧数（默认 2 帧）")
    parser.add_argument("--micro-max-cm", type=float, default=3.0, help="合爪前腕部 SAM3+D405 水平微调最大幅度 cm（默认 3.0，0=关闭）")
    parser.add_argument("--max-obs-age-ms", type=float, default=400.0, help="观测最大允许时效 ms（默认 400ms）")
    parser.add_argument("--reset", action="store_true", help="抓取前自动张开夹爪并复位至 START_Q")
    parser.add_argument("--max-retries", type=int, default=3, help="可恢复失败（如空抓）最大自动重试次数（默认 3，即最多尝试 4 次）")
    parser.add_argument("--log-dir", default="/home/galbot/g1_tools/logs/sam3_vla", help="JSONL 实验遥测日志目录")
    args = parser.parse_args()

    GalbotOrchestratorRunner(args).run()


if __name__ == "__main__":
    main()
