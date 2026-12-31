#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Galbot G1 纯 SDK 上半身自然迎宾 + 视觉自主交互守护进程 (/home/galbot/g1_tools/g1_upper_body_reception.py)
- 仅控制 head / left_arm / right_arm，严格不触碰 leg 与 base（腿部高度 100% 锁定！）
- 自然礼仪姿态（告别机械重复前伸收回）：
  * 空闲待机时双臂在胸前保持沉稳放松、静止不动，仅头部温和注视或轻缓环顾
  * 仅在真正迎宾招手或语音讲解时才做自然、非对称的手势，结束后平稳收回静止
- 智能视觉感知（HEAD_LEFT_CAMERA + YOLOv8-pose FP16 TRT）：
  * 自动识别并过滤静止背景目标（如对面站立的另一台机器人/展架），不再误判为常驻顾客
  * 真实顾客走到桌前（停留 >= 0.6s）立即主动挥手打招呼 + 触发语音问候（冷却 15s）
  * 识别到顾客举手挥手立即挥手回应（冷却 8s）
  * 眼神平滑跟随眼前顾客
- 监听 HTTP 0.0.0.0:8799：提供 / 状态页、/status、/test/wave、/speaking/*
"""
import json
import math
import os
import queue
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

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

from galbot_sdk.g1 import GalbotRobot, SensorType

PORT = int(os.getenv("GALBOT_BRIDGE_PORT", "8799"))
POSE_ENGINE = os.getenv("GALBOT_POSE_ENGINE", "/home/galbot/g1_tools/models/yolov8n-pose_fp16.engine")
ENABLE_VISION = os.getenv("GALBOT_RECEPTION_VISION", "1").strip() not in ("0", "false", "False")

# ============================================================
# 实机标定 G1 A22 关节姿态库（全部严格高位安全净空 z >= 0.94m）
# ============================================================
HEAD_IDLE = [0.0, 0.22]

# 高位折肘安全过渡点（保证启动/退出全程高于桌面 >= 0.94m）
LEFT_FOLDED_HIGH = [1.06, -1.55, -0.52, -2.22, 0.0, 0.0, 0.0]
RIGHT_FOLDED_HIGH = [-1.06, 1.55, 0.52, 2.22, 0.0, 0.0, 0.0]

# 自然沉稳的胸前待机姿态（静止放松，不反复前伸收回）
LEFT_FRONT_READY = [1.04, -1.48, -0.46, -1.86, -0.05, -0.12, 0.0]
RIGHT_FRONT_READY = [-1.04, 1.48, 0.46, 1.86, 0.05, 0.12, 0.0]

# 热情招手（单右手高举自然挥手，左手沉稳轻放）
RIGHT_WAVE_HIGH_A = [-0.48, 1.18, 0.22, 2.04, -0.24, 0.14, 0.0]
RIGHT_WAVE_HIGH_B = [-0.48, 1.18, 0.84, 2.04, 0.24, 0.14, 0.0]
LEFT_WAVE_HIGH_A = [0.52, -1.20, -0.22, -2.04, 0.22, -0.14, 0.0]
LEFT_WAVE_HIGH_B = [0.52, -1.20, -0.82, -2.04, -0.22, -0.14, 0.0]
LEFT_WELCOME_RELAX = [0.96, -1.40, -0.36, -1.80, 0.04, -0.10, 0.0]

# 说话讲解与巡视揽客：自然非对称手势（避免双臂同步机械抽动）
RIGHT_EXPLAIN_EMPH = [-0.82, 1.34, 0.24, 1.70, 0.14, 0.10, 0.0]
LEFT_EXPLAIN_EMPH = [0.82, -1.34, -0.24, -1.70, -0.14, -0.10, 0.0]
LEFT_OPEN_BOTH = [0.88, -1.30, -0.24, -1.72, -0.14, -0.08, 0.0]
RIGHT_OPEN_BOTH = [-0.88, 1.30, 0.24, 1.72, 0.14, 0.08, 0.0]
# 礼仪邀请手势（双手优雅微展“请看展台/欢迎光临”）
LEFT_INVITE_WIDE = [0.76, -1.18, -0.12, -1.64, -0.22, -0.06, 0.0]
RIGHT_INVITE_WIDE = [-0.76, 1.18, 0.12, 1.64, 0.22, 0.06, 0.0]

# ============================================================
# 运行态与视觉状态
# ============================================================
_stop = False
_speaking = False
_current_action = "idle"
_cmd_q: "queue.Queue[tuple]" = queue.Queue()

_state_lock = threading.Lock()
_vision_state = {
    "vision_ready": False,
    "img_size": [0, 0],
    "person_present": False,
    "person_count": 0,
    "raw_det_count": 0,
    "static_bg_count": 0,
    "greet_seq": 0,
    "wave_seq": 0,
    "last_greet_reason": "",
    "last_greet_ts": 0.0,
    "target_head_yaw": 0.0,
    "target_head_pitch": HEAD_IDLE[1],
    "detections": [],
    "person_features": {"clothes_color": "", "wearing_glasses": False},
    "last_greet_features": {"clothes_color": "", "wearing_glasses": False},
    "battery_level": None,
    "charging_status": None,
}


def _analyze_person_features(bgr, box, kpts) -> dict:
    """基于 YOLOv8-pose 关键点 (<2ms) 提取顾客上衣主色调与是否戴眼镜特征，用于个性化迎宾问候。"""
    out = {"clothes_color": "", "wearing_glasses": False}
    if bgr is None or bgr.size == 0:
        return out
    h_img, w_img = bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]

    # 1) 上衣主色提取：优先使用双肩(5,6)与双髋(11,12)围成的胸口中心区域，避开背景和手臂
    try:
        has_sh = kpts[5, 2] > 0.35 and kpts[6, 2] > 0.35
        if has_sh:
            sx1 = min(float(kpts[5, 0]), float(kpts[6, 0]))
            sx2 = max(float(kpts[5, 0]), float(kpts[6, 0]))
            sy = 0.5 * (float(kpts[5, 1]) + float(kpts[6, 1]))
            sw = max(12.0, sx2 - sx1)
            cx1 = int(max(0, sx1 + 0.22 * sw))
            cx2 = int(min(w_img, sx2 - 0.22 * sw))
            cy1 = int(max(0, sy + 0.12 * sw))
            cy2 = int(min(h_img, sy + 0.90 * sw))
        else:
            bw, bh = max(10.0, x2 - x1), max(10.0, y2 - y1)
            cx1 = int(max(0, x1 + 0.30 * bw))
            cx2 = int(min(w_img, x2 - 0.30 * bw))
            cy1 = int(max(0, y1 + 0.28 * bh))
            cy2 = int(min(h_img, y1 + 0.58 * bh))
        if cx2 - cx1 >= 8 and cy2 - cy1 >= 8:
            crop = bgr[cy1:cy2, cx1:cx2]
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            H = hsv[:, :, 0].astype(np.float32)
            S = hsv[:, :, 1].astype(np.float32)
            V = hsv[:, :, 2].astype(np.float32)
            total = float(H.size)
            dark_r = float(np.count_nonzero(V < 62)) / total
            white_r = float(np.count_nonzero((S < 42) & (V > 170))) / total
            gray_r = float(np.count_nonzero((S < 42) & (V >= 62) & (V <= 170))) / total
            chroma_mask = (S >= 42) & (V >= 62)
            chroma_r = float(np.count_nonzero(chroma_mask)) / total
            if chroma_r >= 0.25:
                hc = H[chroma_mask]
                vc = V[chroma_mask]
                buckets = {
                    "红色": int(np.count_nonzero((hc <= 8) | (hc >= 165))),
                    "橙色": int(np.count_nonzero((hc > 8) & (hc <= 20) & (vc >= 115))),
                    "棕色": int(np.count_nonzero((hc > 8) & (hc <= 22) & (vc < 115))),
                    "黄色": int(np.count_nonzero((hc > 20) & (hc <= 36) & (vc >= 115))),
                    "绿色": int(np.count_nonzero((hc > 36) & (hc <= 85))),
                    "蓝色": int(np.count_nonzero((hc > 85) & (hc <= 130))),
                    "紫色": int(np.count_nonzero((hc > 130) & (hc <= 152))),
                    "粉色": int(np.count_nonzero((hc > 152) & (hc < 165))),
                }
                best_col, best_cnt = max(buckets.items(), key=lambda kv: kv[1])
                if best_cnt >= 0.22 * float(hc.size):
                    out["clothes_color"] = best_col
            if not out["clothes_color"]:
                neutral = [("黑色", dark_r), ("白色", white_r), ("灰色", gray_r)]
                best_n, best_nr = max(neutral, key=lambda kv: kv[1])
                if best_nr >= 0.25:
                    out["clothes_color"] = best_n
    except Exception:
        pass

    # 2) 眼镜特征检测：基于双眼关键点(1,2)鼻梁与眼眶区域边缘密度
    try:
        if kpts[1, 2] > 0.40 and kpts[2, 2] > 0.40:
            ex1, ey1 = float(kpts[1, 0]), float(kpts[1, 1])
            ex2, ey2 = float(kpts[2, 0]), float(kpts[2, 1])
            ed = math.hypot(ex2 - ex1, ey2 - ey1)
            if ed >= 14.0:
                lx, rx = min(ex1, ex2), max(ex1, ex2)
                my = 0.5 * (ey1 + ey2)
                gx1 = int(max(0, lx - 0.35 * ed))
                gx2 = int(min(w_img, rx + 0.35 * ed))
                gy1 = int(max(0, my - 0.32 * ed))
                gy2 = int(min(h_img, my + 0.32 * ed))
                bx1 = int(max(0, lx + 0.22 * ed))
                bx2 = int(min(w_img, rx - 0.22 * ed))
                if gx2 - gx1 >= 14 and gy2 - gy1 >= 6 and bx2 - bx1 >= 4:
                    gray = cv2.cvtColor(bgr[gy1:gy2, gx1:gx2], cv2.COLOR_BGR2GRAY)
                    edges = cv2.Canny(gray, 55, 145)
                    eye_edge_ratio = float(np.count_nonzero(edges)) / float(edges.size)
                    b_gray = cv2.cvtColor(bgr[gy1:gy2, bx1:bx2], cv2.COLOR_BGR2GRAY)
                    b_edges = cv2.Canny(b_gray, 55, 145)
                    bridge_ratio = float(np.count_nonzero(b_edges)) / float(b_edges.size)
                    if eye_edge_ratio >= 0.145 and bridge_ratio >= 0.10:
                        out["wearing_glasses"] = True
    except Exception:
        pass
    return out


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


_STATUS_HTML = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>Galbot G1 迎宾与视觉感知状态</title>
<style>body{font-family:system-ui,sans-serif;background:#0f172a;color:#e2e8f0;padding:24px;max-width:720px;margin:auto}
.card{background:#1e293b;border:1px solid #334155;border-radius:12px;padding:18px;margin-bottom:16px}
button{background:#2563eb;color:#fff;border:none;border-radius:8px;padding:10px 18px;font-size:15px;cursor:pointer;margin-right:8px}
button:hover{background:#1d4ed8} pre{background:#020617;padding:12px;border-radius:8px;overflow:auto;font-size:13px}</style></head>
<body><h2>Galbot G1 上半身迎宾与视觉自主交互 (8799)</h2>
<div class="card"><button onclick="fetch('/test/wave',{method:'POST'})">测试挥手打招呼</button>
<button onclick="load()">刷新状态</button></div>
<div class="card"><pre id="out">加载中...</pre></div>
<script>async function load(){const r=await fetch('/status');document.getElementById('out').textContent=JSON.stringify(await r.json(),null,2);}
load();setInterval(load,1500);</script></body></html>"""


class _BridgeHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _reply(self, code: int, obj: dict):
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/" or self.path.startswith("/?"):
            raw = _STATUS_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        elif self.path.startswith("/status") or self.path.startswith("/health"):
            with _state_lock:
                vs = dict(_vision_state)
            self._reply(
                200,
                {
                    "ok": True,
                    "active": not _stop,
                    "speaking": _speaking,
                    "action": _current_action,
                    "vision_ready": vs["vision_ready"],
                    "img_size": vs["img_size"],
                    "person_present": vs["person_present"],
                    "person_count": vs["person_count"],
                    "raw_det_count": vs["raw_det_count"],
                    "static_bg_count": vs["static_bg_count"],
                    "greet_seq": vs["greet_seq"],
                    "wave_seq": vs["wave_seq"],
                    "last_greet_reason": vs["last_greet_reason"],
                    "detections": vs["detections"],
                    "person_features": vs.get("person_features") or {"clothes_color": "", "wearing_glasses": False},
                    "last_greet_features": vs.get("last_greet_features") or vs.get("person_features") or {"clothes_color": "", "wearing_glasses": False},
                    "battery_level": vs["battery_level"],
                    "charging_status": vs["charging_status"],
                },
            )
        else:
            self._reply(404, {"ok": False})

    def do_POST(self):
        global _speaking
        length = int(self.headers.get("Content-Length", "0") or "0")
        body = {}
        if length > 0:
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8", "ignore"))
            except Exception:
                body = {}
        if self.path.startswith("/speaking/prepare"):
            _cmd_q.put(("prepare", ""))
            self._reply(200, {"ok": True})
        elif self.path.startswith("/speaking/start"):
            _speaking = True
            _cmd_q.put(("start", str(body.get("action") or "speak")))
            self._reply(200, {"ok": True})
        elif self.path.startswith("/speaking/stop"):
            _speaking = False
            _cmd_q.put(("stop", ""))
            self._reply(200, {"ok": True})
        elif self.path.startswith("/test/wave"):
            _cmd_q.put(("auto_greet", "manual_test"))
            self._reply(200, {"ok": True})
        else:
            self._reply(404, {"ok": False})


def _move(robot: GalbotRobot, group: str, q: list, speed: float = 0.45, wait: bool = False):
    try:
        robot.set_joint_positions(q, [group], [], wait, speed, 8.0)
    except Exception:
        pass


def _get_head_target() -> list:
    with _state_lock:
        if _vision_state["person_present"]:
            return [_vision_state["target_head_yaw"], _vision_state["target_head_pitch"]]
    return list(HEAD_IDLE)


def _perform_wave_greet(robot: GalbotRobot, *, check_speaking: bool = False, double_hand: bool = False):
    head_q = _get_head_target()
    _move(robot, "head", [head_q[0], max(0.14, head_q[1] - 0.04)], speed=0.45, wait=False)
    if double_hand:
        _move(robot, "left_arm", LEFT_WAVE_HIGH_A, speed=0.52, wait=False)
    else:
        _move(robot, "left_arm", LEFT_WELCOME_RELAX, speed=0.42, wait=False)
    _move(robot, "right_arm", RIGHT_WAVE_HIGH_A, speed=0.55, wait=True)
    for _ in range(2):
        if _stop or (check_speaking and not _speaking):
            break
        if double_hand:
            _move(robot, "left_arm", LEFT_WAVE_HIGH_B, speed=0.68, wait=False)
        _move(robot, "right_arm", RIGHT_WAVE_HIGH_B, speed=0.68, wait=True)
        if _stop or (check_speaking and not _speaking):
            break
        if double_hand:
            _move(robot, "left_arm", LEFT_WAVE_HIGH_A, speed=0.68, wait=False)
        _move(robot, "right_arm", RIGHT_WAVE_HIGH_A, speed=0.68, wait=True)


def _vision_loop(robot: GalbotRobot):
    """后台 ~3 FPS 视觉感知线程：带静止背景过滤（排除对面另一台机器人/展架），只对真实顾客响应"""
    if not ENABLE_VISION or not os.path.isfile(POSE_ENGINE):
        print(f"[upper_reception] Vision disabled or engine missing ({POSE_ENGINE}).", flush=True)
        return
    try:
        from pose_track_and_release import TrtPoseRunner, decode_rgb
        runner = TrtPoseRunner(POSE_ENGINE, input_size=416)
    except Exception as e:
        print(f"[upper_reception] Vision TRT load skipped: {e}", flush=True)
        return

    with _state_lock:
        _vision_state["vision_ready"] = True
    print("[upper_reception] Vision awareness ACTIVE (static-bg filter + eye-contact + auto-greet + wave-back)!", flush=True)

    # 跟踪器：识别并自动屏蔽静止不动的背景类人目标（如对面机器人）
    # tracks: list of dict {cx, cy, bh, first_ts, last_ts, last_move_ts, is_static}
    tracks = []
    person_seen_since = 0.0
    person_absent_since = time.monotonic() - 10.0
    was_absent_long = True
    last_auto_greet_ts = 0.0
    last_wave_back_ts = 0.0
    wave_frames = 0
    smooth_yaw = 0.0
    smooth_pitch = HEAD_IDLE[1]

    try:
        while not _stop:
            time.sleep(0.30)
            pkt = robot.get_rgb_data(SensorType.HEAD_LEFT_CAMERA)
            bgr = decode_rgb(pkt)
            if bgr is None or bgr.size == 0:
                continue
            h, w = bgr.shape[:2]
            dets = runner.infer(bgr, conf_th=0.42, iou_th=0.50)
            now = time.monotonic()

            # 清理 3s 未出现的旧轨迹
            tracks = [tr for tr in tracks if now - tr["last_ts"] <= 3.0]

            active_humans = []
            det_summary = []
            static_count = 0

            for d in dets:
                x1, y1, x2, y2 = d["box"]
                bh = max(1.0, y2 - y1)
                cx = 0.5 * (x1 + x2)
                cy = 0.5 * (y1 + y2)
                pct_h = bh / float(h)

                # 过滤太远的路人（框高 < 24% 画面高度）
                if pct_h < 0.24:
                    continue

                # 检测是否在挥手（手腕高于肩部）
                kpts = d["kpts"]
                waving = False
                for w_idx, s_idx in ((9, 5), (10, 6)):
                    if kpts[w_idx, 2] > 0.35 and kpts[s_idx, 2] > 0.35:
                        if kpts[w_idx, 1] < kpts[s_idx, 1] - 0.04 * h:
                            waving = True
                            break

                # 匹配已有轨迹
                matched = None
                best_dist = 1e9
                for tr in tracks:
                    dist = math.hypot(cx - tr["cx"], cy - tr["cy"]) + abs(bh - tr["bh"])
                    if dist < 0.14 * h and dist < best_dist:
                        best_dist = dist
                        matched = tr

                if matched is None:
                    matched = {
                        "cx": cx,
                        "cy": cy,
                        "bh": bh,
                        "anchor_cx": cx,
                        "anchor_cy": cy,
                        "anchor_bh": bh,
                        "first_ts": now,
                        "last_ts": now,
                        "last_move_ts": now,
                        "is_static": False,
                    }
                    tracks.append(matched)
                else:
                    matched["last_ts"] = now
                    drift = math.hypot(cx - matched["anchor_cx"], cy - matched["anchor_cy"]) + abs(bh - matched["anchor_bh"])
                    # 发生明显移动或挥手 -> 刷新为活动真人
                    if drift >= 0.032 * h or waving:
                        matched["anchor_cx"] = cx
                        matched["anchor_cy"] = cy
                        matched["anchor_bh"] = bh
                        matched["last_move_ts"] = now
                        matched["is_static"] = False
                    # 若框高不是极近距离（<52%画面）且连续静止超过 4.5s -> 判定为背景静止物体（如对面机器人）
                    elif pct_h < 0.52 and (now - matched["last_move_ts"] >= 4.5):
                        matched["is_static"] = True
                    matched["cx"] = 0.6 * matched["cx"] + 0.4 * cx
                    matched["cy"] = 0.6 * matched["cy"] + 0.4 * cy
                    matched["bh"] = 0.6 * matched["bh"] + 0.4 * bh

                if matched["is_static"]:
                    static_count += 1
                else:
                    active_humans.append((bh, d, waving))

                det_summary.append({
                    "box_h": round(bh),
                    "pct_h": round(pct_h * 100.0, 1),
                    "cx": round(cx),
                    "cy": round(cy),
                    "is_static": matched["is_static"],
                    "waving": waving,
                })

            with _state_lock:
                _vision_state["img_size"] = [w, h]
                _vision_state["raw_det_count"] = len(dets)
                _vision_state["static_bg_count"] = static_count
                _vision_state["detections"] = det_summary

            if not active_humans:
                wave_frames = 0
                if person_seen_since > 0.0:
                    person_absent_since = now
                    person_seen_since = 0.0
                if now - person_absent_since >= 2.0:
                    was_absent_long = True
                smooth_yaw = smooth_yaw * 0.85
                smooth_pitch = smooth_pitch * 0.85 + HEAD_IDLE[1] * 0.15
                with _state_lock:
                    _vision_state["person_present"] = False
                    _vision_state["person_count"] = 0
                    _vision_state["target_head_yaw"] = smooth_yaw
                    _vision_state["target_head_pitch"] = smooth_pitch
                continue

            active_humans.sort(key=lambda item: item[0], reverse=True)
            primary_bh, primary, primary_waving = active_humans[0]
            x1, y1, x2, y2 = primary["box"]
            kpts = primary["kpts"]

            # 1) 眼神跟随：优先盯鼻子(0)，其次双肩中点(5,6)，兜底框上方 1/4
            if kpts[0, 2] > 0.35:
                tx, ty = float(kpts[0, 0]), float(kpts[0, 1])
            elif kpts[5, 2] > 0.35 and kpts[6, 2] > 0.35:
                tx = 0.5 * float(kpts[5, 0] + kpts[6, 0])
                ty = 0.5 * float(kpts[5, 1] + kpts[6, 1]) - 0.06 * h
            else:
                tx = 0.5 * (x1 + x2)
                ty = y1 + 0.25 * (y2 - y1)

            nx = (tx - 0.5 * w) / (0.5 * w)
            ny = (ty - 0.42 * h) / (0.5 * h)
            des_yaw = _clamp(smooth_yaw - 0.20 * nx, -0.38, 0.38)
            des_pitch = _clamp(smooth_pitch + 0.12 * ny, 0.12, 0.34)
            smooth_yaw = 0.72 * smooth_yaw + 0.28 * des_yaw
            smooth_pitch = 0.72 * smooth_pitch + 0.28 * des_pitch

            if person_seen_since == 0.0:
                person_seen_since = now

            p_feats = _analyze_person_features(bgr, primary["box"], kpts)
            with _state_lock:
                _vision_state["person_present"] = True
                _vision_state["person_count"] = len(active_humans)
                _vision_state["target_head_yaw"] = smooth_yaw
                _vision_state["target_head_pitch"] = smooth_pitch
                _vision_state["person_features"] = p_feats

            # 2) 挥手即时回应（连续 2 帧确认，冷却 8s）
            any_waving = any(item[2] for item in active_humans)
            if any_waving:
                wave_frames += 1
            else:
                wave_frames = 0

            if wave_frames >= 2 and (now - last_wave_back_ts >= 8.0) and not _speaking:
                last_wave_back_ts = now
                wave_frames = 0
                with _state_lock:
                    _vision_state["wave_seq"] += 1
                    if now - last_auto_greet_ts >= 8.0:
                        last_auto_greet_ts = now
                        _vision_state["greet_seq"] += 1
                        _vision_state["last_greet_reason"] = "person_waved"
                        _vision_state["last_greet_features"] = dict(p_feats)
                        _vision_state["last_greet_ts"] = time.time()
                print("[upper_reception][VISION] Customer waved -> waving back!", flush=True)
                _cmd_q.put(("auto_greet", "person_waved"))
                continue

            # 3) 新顾客到来桌前主动打招呼（停留 >= 0.5s，冷却 8s）
            if (
                was_absent_long
                and (now - person_seen_since >= 0.5)
                and (now - last_auto_greet_ts >= 8.0)
                and not _speaking
            ):
                was_absent_long = False
                last_auto_greet_ts = now
                with _state_lock:
                    _vision_state["greet_seq"] += 1
                    _vision_state["last_greet_reason"] = "person_arrived"
                    _vision_state["last_greet_features"] = dict(p_feats)
                    _vision_state["last_greet_ts"] = time.time()
                print(
                    f"[{time.strftime('%H:%M:%S')}][upper_reception][VISION] Real customer arrived (count={len(active_humans)}, bh={primary_bh:.0f}px) -> auto greeting!",
                    flush=True,
                )
                _cmd_q.put(("auto_greet", "person_arrived"))
    finally:
        try:
            runner.close()
        except Exception:
            pass


def _motion_loop():
    global _current_action
    robot = GalbotRobot()
    sensors = {SensorType.HEAD_LEFT_CAMERA} if ENABLE_VISION else set()
    init_ok = False
    for attempt in range(1, 4):
        if _stop:
            return
        if robot.init(sensors):
            init_ok = True
            break
        print(f"[upper_reception] GalbotRobot.init with camera failed (attempt {attempt}/3); retrying...", flush=True)
        time.sleep(2.0)
    if not init_ok:
        print("[upper_reception] Retrying GalbotRobot.init without camera...", flush=True)
        if robot.init(set()):
            init_ok = True
            sensors = set()
    if not init_ok:
        print("[upper_reception] GalbotRobot.init failed after retries -> exiting so port 8799 is released!", flush=True)
        os._exit(1)
    # Re-assert signal handlers in case C++ SDK init replaced them
    if _sig_handler_ref is not None:
        try:
            signal.signal(signal.SIGINT, _sig_handler_ref)
            signal.signal(signal.SIGTERM, _sig_handler_ref)
        except Exception:
            pass
    try:
        def _refresh_bms():
            try:
                b = robot.get_bms_information() or {}
                lvl = b.get("battery_level")
                chg = b.get("charging_status")
                with _state_lock:
                    _vision_state["battery_level"] = round(float(lvl), 1) if lvl is not None else None
                    _vision_state["charging_status"] = chg
                return chg
            except Exception:
                return None

        time.sleep(0.5)
        chg_now = _refresh_bms()
        if chg_now is not False:
            print("[upper_reception] Robot is charging; staying in read-only standby (auto-resumes when unplugged).", flush=True)
            while not _stop:
                time.sleep(3.0)
                if _refresh_bms() is False:
                    print("[upper_reception] Charger unplugged -> activating upper-body reception!", flush=True)
                    break
            if _stop:
                return

        for g in ("head", "left_arm", "right_arm"):
            st = robot.start_controller(g)
            print(f"[upper_reception] start_controller({g}) -> {st}", flush=True)

        # 高位安全展开至自然沉稳的胸前待机位（仅启动时展开一次，待机时双臂保持静止！）
        _move(robot, "head", HEAD_IDLE, speed=0.45, wait=False)
        _move(robot, "left_arm", LEFT_FOLDED_HIGH, speed=0.55, wait=False)
        _move(robot, "right_arm", RIGHT_FOLDED_HIGH, speed=0.55, wait=True)
        _move(robot, "left_arm", LEFT_FRONT_READY, speed=0.45, wait=False)
        _move(robot, "right_arm", RIGHT_FRONT_READY, speed=0.45, wait=True)
        print("[upper_reception] Calm front-of-chest reception ACTIVE (leg height locked)!", flush=True)

        if sensors:
            threading.Thread(target=_vision_loop, args=(robot,), daemon=True).start()

        t_speak_gest = time.monotonic()
        t_head_track = time.monotonic()
        t_idle_look = time.monotonic()
        t_bms_poll = time.monotonic()
        explain_phase = 0
        look_dir = 1
        last_sent_head = list(HEAD_IDLE)

        while not _stop:
            try:
                ev, act = _cmd_q.get(timeout=0.15)
            except queue.Empty:
                ev, act = None, None

            if ev == "prepare":
                _current_action = "listening"
                hq = _get_head_target()
                _move(robot, "head", [hq[0], max(0.14, hq[1] - 0.03)], speed=0.48, wait=False)
                _move(robot, "left_arm", LEFT_FRONT_READY, speed=0.38, wait=False)
                _move(robot, "right_arm", RIGHT_FRONT_READY, speed=0.38, wait=False)
                continue

            if ev == "stop":
                _current_action = "idle"
                hq = _get_head_target()
                _move(robot, "head", hq, speed=0.35, wait=False)
                _move(robot, "left_arm", LEFT_FRONT_READY, speed=0.38, wait=False)
                _move(robot, "right_arm", RIGHT_FRONT_READY, speed=0.38, wait=False)
                t_idle_look = time.monotonic()
                continue

            if ev == "auto_greet":
                if _speaking:
                    continue
                _current_action = f"auto_{act}"
                _perform_wave_greet(robot, check_speaking=False, double_hand=(act == "person_waved"))
                if not _stop and not _speaking:
                    _move(robot, "left_arm", LEFT_FRONT_READY, speed=0.40, wait=False)
                    _move(robot, "right_arm", RIGHT_FRONT_READY, speed=0.40, wait=False)
                    _current_action = "idle"
                t_idle_look = time.monotonic()
                continue

            if ev == "start":
                _current_action = act or "speak"
                hq = _get_head_target()
                if act in ("double_greet", "patrol_wave"):
                    _perform_wave_greet(robot, check_speaking=True, double_hand=False)
                elif act == "joyful_cheer":
                    _perform_wave_greet(robot, check_speaking=True, double_hand=True)
                elif act == "patrol_invite":
                    # 仿官方 reception 巡视揽客礼仪：温柔环顾 + 双手优雅微展欢迎
                    _move(robot, "head", [0.18, 0.20], speed=0.32, wait=False)
                    _move(robot, "left_arm", LEFT_INVITE_WIDE, speed=0.38, wait=False)
                    _move(robot, "right_arm", RIGHT_INVITE_WIDE, speed=0.38, wait=True)
                    if not _stop and _speaking:
                        _move(robot, "head", [-0.18, 0.20], speed=0.30, wait=True)
                    if not _stop and _speaking:
                        _move(robot, "head", [hq[0], 0.22], speed=0.32, wait=False)
                elif act == "bow":
                    _move(robot, "left_arm", LEFT_OPEN_BOTH, speed=0.40, wait=False)
                    _move(robot, "right_arm", RIGHT_OPEN_BOTH, speed=0.40, wait=False)
                    _move(robot, "head", [hq[0], 0.42], speed=0.40, wait=True)
                    time.sleep(0.35)
                    _move(robot, "head", hq, speed=0.40, wait=False)
                else:
                    explain_phase = (explain_phase + 1) % 3
                    if explain_phase == 0:
                        _move(robot, "head", [_clamp(hq[0] + 0.05, -0.38, 0.38), hq[1]], speed=0.36, wait=False)
                        _move(robot, "left_arm", LEFT_FRONT_READY, speed=0.36, wait=False)
                        _move(robot, "right_arm", RIGHT_EXPLAIN_EMPH, speed=0.42, wait=True)
                    elif explain_phase == 1:
                        _move(robot, "head", [_clamp(hq[0] - 0.05, -0.38, 0.38), hq[1]], speed=0.36, wait=False)
                        _move(robot, "right_arm", RIGHT_FRONT_READY, speed=0.36, wait=False)
                        _move(robot, "left_arm", LEFT_EXPLAIN_EMPH, speed=0.42, wait=True)
                    else:
                        _move(robot, "head", [hq[0], max(0.14, hq[1] - 0.02)], speed=0.36, wait=False)
                        _move(robot, "left_arm", LEFT_OPEN_BOTH, speed=0.40, wait=False)
                        _move(robot, "right_arm", RIGHT_OPEN_BOTH, speed=0.40, wait=True)
                t_speak_gest = time.monotonic()
                continue

            now = time.monotonic()
            if now - t_bms_poll >= 5.0:
                t_bms_poll = now
                _refresh_bms()
            # 持续播报期间：温和非对称手势（2.4s 切换一次，避免机械抽动）
            if _speaking:
                if now - t_speak_gest >= 2.4:
                    t_speak_gest = now
                    explain_phase = (explain_phase + 1) % 3
                    hq = _get_head_target()
                    if explain_phase == 0:
                        _move(robot, "head", [_clamp(hq[0] + 0.05, -0.38, 0.38), hq[1]], speed=0.28, wait=False)
                        _move(robot, "left_arm", LEFT_FRONT_READY, speed=0.30, wait=False)
                        _move(robot, "right_arm", RIGHT_EXPLAIN_EMPH, speed=0.34, wait=False)
                    elif explain_phase == 1:
                        _move(robot, "head", [_clamp(hq[0] - 0.05, -0.38, 0.38), hq[1]], speed=0.28, wait=False)
                        _move(robot, "right_arm", RIGHT_FRONT_READY, speed=0.30, wait=False)
                        _move(robot, "left_arm", LEFT_EXPLAIN_EMPH, speed=0.34, wait=False)
                    else:
                        _move(robot, "head", [hq[0], max(0.14, hq[1] - 0.02)], speed=0.28, wait=False)
                        _move(robot, "left_arm", LEFT_OPEN_BOTH, speed=0.32, wait=False)
                        _move(robot, "right_arm", RIGHT_OPEN_BOTH, speed=0.32, wait=False)
            else:
                # 空闲待机：双臂保持沉稳静止！仅头部做眼神跟随或轻缓环顾
                with _state_lock:
                    has_person = _vision_state["person_present"]
                    tyaw = _vision_state["target_head_yaw"]
                    tpitch = _vision_state["target_head_pitch"]
                if has_person and (now - t_head_track >= 0.45):
                    if abs(tyaw - last_sent_head[0]) >= 0.04 or abs(tpitch - last_sent_head[1]) >= 0.03:
                        last_sent_head = [tyaw, tpitch]
                        _move(robot, "head", last_sent_head, speed=0.32, wait=False)
                        t_head_track = now
                elif (not has_person) and (now - t_idle_look >= 6.0):
                    t_idle_look = now
                    look_dir = -look_dir
                    last_sent_head = [0.14 * look_dir, HEAD_IDLE[1]]
                    _move(robot, "head", last_sent_head, speed=0.20, wait=False)
    finally:
        try:
            _move(robot, "head", HEAD_IDLE, speed=0.55, wait=False)
            _move(robot, "left_arm", LEFT_FOLDED_HIGH, speed=0.70, wait=False)
            _move(robot, "right_arm", RIGHT_FOLDED_HIGH, speed=0.70, wait=False)
            time.sleep(0.25)
        except Exception:
            pass
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()
        print("[upper_reception] Stopped and released SDK cleanly.", flush=True)


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


_sig_handler_ref = None


def main():
    global _stop, _sig_handler_ref
    srv = _ReusableThreadingHTTPServer(("0.0.0.0", PORT), _BridgeHandler)

    def _on_sig(s, f):
        global _stop
        _stop = True
        threading.Thread(target=srv.shutdown, daemon=True).start()

    _sig_handler_ref = _on_sig
    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    t = threading.Thread(target=_motion_loop, daemon=True)
    t.start()
    print(f"[upper_reception] HTTP bridge listening on 0.0.0.0:{PORT}", flush=True)
    srv.serve_forever()
    t.join(timeout=3.0)


if __name__ == "__main__":
    main()
