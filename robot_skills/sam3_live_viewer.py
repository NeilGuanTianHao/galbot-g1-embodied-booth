#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Galbot G1 SAM 3 实时视觉画面查看与交互式标注工作台
运行在机器人本体（192.168.31.167:8890），直接读取头部/左腕相机并调用 192.168.31.37:8001 SAM 3 服务：
  - 浏览器访问 http://192.168.31.167:8890
  - 支持切换头部左目 / 左腕相机，支持多提示词（basket, toy, object 等）与三色玩偶自动分类
  - 支持在画面上直接拖拽新增标注框、修改标签名、删除误检、保存至机器人标注目录或导出 JSON / YOLO / PNG
  - 纯只读相机服务（绝不下发任何机械臂或夹爪运动命令）
"""

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import signal
import sys
import threading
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
from galbot_sdk.g1 import GalbotRobot, SensorType
from sam3_visual_servo_grasp import color_match_ratio, decode_bgr

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Galbot G1 SAM 3 实时视觉与标注工作台</title>
<style>
  :root {
    --bg: #0f172a; --panel: #1e293b; --border: #334155;
    --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8;
    --green: #22c55e; --red: #ef4444; --amber: #f59e0b;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: "Segoe UI", "Microsoft YaHei", sans-serif; background: var(--bg); color: var(--text); display: flex; flex-direction: column; height: 100vh; overflow: hidden; }
  header { padding: 10px 16px; background: var(--panel); border-bottom: 1px solid var(--border); display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  header h1 { font-size: 16px; margin: 0 10px 0 0; color: var(--accent); white-space: nowrap; }
  select, input[type="text"], input[type="number"], button {
    background: #0f172a; color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 6px 10px; font-size: 13px;
  }
  button { cursor: pointer; transition: 0.15s; }
  button:hover { border-color: var(--accent); color: #fff; }
  button.primary { background: #0284c7; border-color: #0284c7; color: #fff; font-weight: 600; }
  button.primary:hover { background: #0369a1; }
  button.success { background: #16a34a; border-color: #16a34a; color: #fff; font-weight: 600; }
  button.danger { background: #b91c1c; border-color: #b91c1c; color: #fff; }
  button.active { background: #f59e0b; border-color: #f59e0b; color: #0f172a; font-weight: 700; }
  .main { display: flex; flex: 1; min-height: 0; }
  .canvas-wrap { flex: 1; position: relative; display: flex; align-items: center; justify-content: center; background: #020617; overflow: hidden; padding: 10px; }
  canvas { max-width: 100%; max-height: 100%; border: 1px solid var(--border); border-radius: 8px; cursor: crosshair; background: #000; }
  .sidebar { width: 360px; background: var(--panel); border-left: 1px solid var(--border); display: flex; flex-direction: column; padding: 12px; gap: 10px; overflow-y: auto; }
  .card { background: #0f172a; border: 1px solid var(--border); border-radius: 8px; padding: 10px; }
  .card h3 { margin: 0 0 8px 0; font-size: 13px; color: var(--accent); display: flex; justify-content: space-between; align-items: center; }
  .row { display: flex; gap: 6px; align-items: center; flex-wrap: wrap; }
  .preset-btn { padding: 4px 8px; font-size: 12px; }
  .ann-list { display: flex; flex-direction: column; gap: 6px; max-height: 360px; overflow-y: auto; }
  .ann-item { background: #1e293b; border: 1px solid var(--border); border-radius: 6px; padding: 6px 8px; display: flex; flex-direction: column; gap: 4px; font-size: 12px; }
  .ann-item.selected { border-color: var(--amber); background: #292524; }
  .ann-top { display: flex; align-items: center; gap: 6px; }
  .swatch { width: 12px; height: 12px; border-radius: 3px; flex-shrink: 0; }
  .ann-top input { flex: 1; padding: 3px 6px; font-size: 12px; }
  .ann-meta { color: var(--muted); font-size: 11px; display: flex; justify-content: space-between; }
  .status-bar { padding: 6px 16px; background: #0b1220; border-top: 1px solid var(--border); font-size: 12px; color: var(--muted); display: flex; justify-content: space-between; }
</style>
</head>
<body>
<header>
  <h1>Galbot G1 SAM 3 视觉与标注</h1>
  <select id="camSel">
    <option value="head_left">头部左目 (HEAD_LEFT)</option>
    <option value="left_hand">左腕相机 (LEFT_ARM)</option>
  </select>
  <input id="promptInput" type="text" value="basket, toy" style="width:200px" placeholder="SAM3 提示词，逗号分隔" />
  <label style="font-size:12px;color:var(--muted)">阈值
    <input id="threshInput" type="number" step="0.05" min="0.15" max="0.90" value="0.35" style="width:62px" />
  </label>
  <button class="primary" id="btnCapture">抓拍并识别</button>
  <button id="btnAuto">开启实时刷新</button>
  <label style="font-size:12px;color:var(--muted)"><input type="checkbox" id="chkAutoColor" checked /> 玩偶自动三色分类</label>
</header>

<div class="main">
  <div class="canvas-wrap">
    <canvas id="cv"></canvas>
  </div>
  <div class="sidebar">
    <div class="card">
      <h3>快捷识别预设</h3>
      <div class="row">
        <button class="preset-btn" onclick="applyPreset('basket, toy', true)">全部(篮子+玩偶)</button>
        <button class="preset-btn" onclick="applyPreset('basket', false)">仅篮子</button>
        <button class="preset-btn" onclick="applyPreset('toy', true)">仅玩偶(三色)</button>
        <button class="preset-btn" onclick="applyPreset('object', true)">宽泛 object</button>
      </div>
    </div>

    <div class="card">
      <h3>手动标注工具（鼠标在画面拖拽画框）</h3>
      <div class="row" style="margin-bottom:6px">
        <select id="drawLabelSel" style="flex:1">
          <option value="blue_cow">blue_cow (蓝色奶牛)</option>
          <option value="red_tiger">red_tiger (红色老虎)</option>
          <option value="yellow_chick">yellow_chick (黄色小鸡)</option>
          <option value="basket">basket (篮子)</option>
          <option value="custom">自定义标签...</option>
        </select>
        <input id="customLabel" type="text" placeholder="自定义名" style="width:95px;display:none" />
      </div>
      <div class="row">
        <button id="btnDrawMode" class="active">画框模式: 开</button>
        <button id="btnClearManual">清空手动框</button>
        <button class="danger" id="btnClearAll">清空全部</button>
      </div>
    </div>

    <div class="card" style="flex:1;display:flex;flex-direction:column;min-height:0">
      <h3>
        <span>当前识别与标注 (<span id="annCount">0</span>)</span>
        <span style="font-weight:400;color:var(--muted);font-size:11px">点击高亮/改名</span>
      </h3>
      <div class="ann-list" id="annList"></div>
    </div>

    <div class="card">
      <h3>保存与导出标注</h3>
      <div class="row">
        <button class="success" id="btnSaveServer" style="flex:1">保存到机器人数据集</button>
      </div>
      <div class="row" style="margin-top:6px">
        <button id="btnExportJson" style="flex:1">下载 JSON</button>
        <button id="btnExportPng" style="flex:1">下载标注图 PNG</button>
      </div>
      <div id="saveMsg" style="font-size:11px;color:var(--green);margin-top:6px;word-break:break-all"></div>
    </div>
  </div>
</div>

<div class="status-bar">
  <span id="statusLeft">就绪 — 点击「抓拍并识别」拉取机器人实时画面与 SAM 3 结果</span>
  <span id="statusRight">机器人: 192.168.31.167 | SAM 3: 192.168.31.37:8001</span>
</div>

<script>
const cv = document.getElementById('cv');
const ctx = cv.getContext('2d');
let imgObj = new Image();
let rawImageB64 = '';
let imgW = 1280, imgH = 992;
let annotations = []; // {id, label, score, bbox:[x1,y1,x2,y2], source:'sam3'|'manual', prompt}
let selectedId = null;
let drawMode = true;
let dragging = false;
let dragStart = null;
let dragCurr = null;
let autoTimer = null;
let nextId = 1;

const COLORS = {
  blue_cow: '#38bdf8',
  red_tiger: '#f87171',
  yellow_chick: '#facc15',
  basket: '#4ade80',
  toy: '#c084fc',
  object: '#fb923c',
};
function colorFor(label) {
  if (COLORS[label]) return COLORS[label];
  let h = 0;
  for (let i = 0; i < label.length; i++) h = (h * 31 + label.charCodeAt(i)) % 360;
  return `hsl(${h}, 85%, 62%)`;
}

document.getElementById('drawLabelSel').onchange = (e) => {
  document.getElementById('customLabel').style.display = e.target.value === 'custom' ? 'inline-block' : 'none';
};
function currentDrawLabel() {
  const v = document.getElementById('drawLabelSel').value;
  if (v === 'custom') return document.getElementById('customLabel').value.trim() || 'object';
  return v;
}

document.getElementById('btnDrawMode').onclick = () => {
  drawMode = !drawMode;
  const b = document.getElementById('btnDrawMode');
  b.textContent = drawMode ? '画框模式: 开' : '画框模式: 关';
  b.classList.toggle('active', drawMode);
  cv.style.cursor = drawMode ? 'crosshair' : 'pointer';
};

function applyPreset(prompt, autoColor) {
  document.getElementById('promptInput').value = prompt;
  document.getElementById('chkAutoColor').checked = autoColor;
  captureAndDetect();
}

async function captureAndDetect() {
  const cam = document.getElementById('camSel').value;
  const prompt = document.getElementById('promptInput').value.trim() || 'toy';
  const thresh = parseFloat(document.getElementById('threshInput').value) || 0.35;
  const autoColor = document.getElementById('chkAutoColor').checked;
  document.getElementById('statusLeft').textContent = `正在抓拍 ${cam} 并调用 SAM 3 (${prompt})...`;
  try {
    const resp = await fetch('/api/detect', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({camera: cam, prompts: prompt, score_thresh: thresh, auto_color: autoColor}),
    });
    const data = await resp.json();
    if (!data.ok) throw new Error(data.error || 'detect failed');
    rawImageB64 = data.image_b64;
    imgW = data.width; imgH = data.height;
    const manualKeep = autoTimer ? [] : annotations.filter(a => a.source === 'manual');
    annotations = data.detections.map(d => ({
      id: nextId++,
      label: d.label,
      score: d.score,
      bbox: d.bbox_xyxy,
      source: 'sam3',
      prompt: d.prompt || '',
    })).concat(manualKeep);
    imgObj = new Image();
    imgObj.onload = () => {
      cv.width = imgW; cv.height = imgH;
      render();
      renderList();
    };
    imgObj.src = 'data:image/jpeg;base64,' + rawImageB64;
    document.getElementById('statusLeft').textContent =
      `已更新 ${cam} (${imgW}x${imgH}) | SAM 3 耗时 ${data.total_ms}ms | 检出 ${data.detections.length} 个目标`;
  } catch (err) {
    document.getElementById('statusLeft').textContent = '错误: ' + err.message;
  }
}

function render() {
  if (!imgObj.complete || !cv.width) return;
  ctx.clearRect(0, 0, cv.width, cv.height);
  ctx.drawImage(imgObj, 0, 0, cv.width, cv.height);
  for (const a of annotations) {
    const [x1, y1, x2, y2] = a.bbox;
    const col = colorFor(a.label);
    const isSel = a.id === selectedId;
    ctx.lineWidth = isSel ? 4 : 2.5;
    ctx.strokeStyle = col;
    ctx.fillStyle = col + '28';
    ctx.fillRect(x1, y1, x2 - x1, y2 - y1);
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    const txt = a.source === 'manual' ? `[手动] ${a.label}` : `${a.label} ${(a.score*100).toFixed(0)}%`;
    ctx.font = 'bold 16px "Segoe UI", sans-serif';
    const tw = ctx.measureText(txt).width + 10;
    const ty = Math.max(22, y1);
    ctx.fillStyle = col;
    ctx.fillRect(x1, ty - 22, tw, 22);
    ctx.fillStyle = '#020617';
    ctx.fillText(txt, x1 + 5, ty - 5);
  }
  if (dragging && dragStart && dragCurr) {
    const x = Math.min(dragStart.x, dragCurr.x);
    const y = Math.min(dragStart.y, dragCurr.y);
    const w = Math.abs(dragCurr.x - dragStart.x);
    const h = Math.abs(dragCurr.y - dragStart.y);
    ctx.lineWidth = 3;
    ctx.setLineDash([6, 4]);
    ctx.strokeStyle = '#facc15';
    ctx.strokeRect(x, y, w, h);
    ctx.setLineDash([]);
  }
}

function renderList() {
  document.getElementById('annCount').textContent = annotations.length;
  const list = document.getElementById('annList');
  list.innerHTML = '';
  for (const a of annotations) {
    const div = document.createElement('div');
    div.className = 'ann-item' + (a.id === selectedId ? ' selected' : '');
    div.onclick = () => { selectedId = a.id; render(); renderList(); };
    const top = document.createElement('div');
    top.className = 'ann-top';
    const sw = document.createElement('div');
    sw.className = 'swatch';
    sw.style.background = colorFor(a.label);
    const inp = document.createElement('input');
    inp.value = a.label;
    inp.onclick = (e) => e.stopPropagation();
    inp.onchange = (e) => { a.label = e.target.value.trim() || 'object'; render(); renderList(); };
    const del = document.createElement('button');
    del.textContent = '删';
    del.style.padding = '2px 6px';
    del.onclick = (e) => {
      e.stopPropagation();
      annotations = annotations.filter(x => x.id !== a.id);
      if (selectedId === a.id) selectedId = null;
      render(); renderList();
    };
    top.append(sw, inp, del);
    const meta = document.createElement('div');
    meta.className = 'ann-meta';
    const b = a.bbox.map(v => Math.round(v));
    meta.innerHTML = `<span>${a.source === 'manual' ? '手动标注' : 'SAM3 ' + (a.score*100).toFixed(1) + '%'}</span><span>[${b.join(', ')}]</span>`;
    div.append(top, meta);
    list.append(div);
  }
}

function canvasPos(e) {
  const rect = cv.getBoundingClientRect();
  return {
    x: (e.clientX - rect.left) * (cv.width / rect.width),
    y: (e.clientY - rect.top) * (cv.height / rect.height),
  };
}
cv.onmousedown = (e) => {
  if (!rawImageB64) return;
  const p = canvasPos(e);
  if (!drawMode) {
    const hit = annotations.find(a => p.x >= a.bbox[0] && p.x <= a.bbox[2] && p.y >= a.bbox[1] && p.y <= a.bbox[3]);
    selectedId = hit ? hit.id : null;
    render(); renderList();
    return;
  }
  dragging = true;
  dragStart = p;
  dragCurr = p;
};
cv.onmousemove = (e) => {
  if (!dragging) return;
  dragCurr = canvasPos(e);
  render();
};
cv.onmouseup = () => {
  if (!dragging) return;
  dragging = false;
  const x1 = Math.max(0, Math.min(dragStart.x, dragCurr.x));
  const y1 = Math.max(0, Math.min(dragStart.y, dragCurr.y));
  const x2 = Math.min(imgW, Math.max(dragStart.x, dragCurr.x));
  const y2 = Math.min(imgH, Math.max(dragStart.y, dragCurr.y));
  if (x2 - x1 >= 10 && y2 - y1 >= 10) {
    const obj = { id: nextId++, label: currentDrawLabel(), score: 1.0, bbox: [x1, y1, x2, y2], source: 'manual', prompt: 'manual' };
    annotations.push(obj);
    selectedId = obj.id;
  }
  dragStart = dragCurr = null;
  render(); renderList();
};

document.getElementById('btnCapture').onclick = captureAndDetect;
document.getElementById('btnAuto').onclick = () => {
  const b = document.getElementById('btnAuto');
  if (autoTimer) {
    clearInterval(autoTimer); autoTimer = null;
    b.textContent = '开启实时刷新'; b.classList.remove('active');
  } else {
    captureAndDetect();
    autoTimer = setInterval(captureAndDetect, 1800);
    b.textContent = '停止实时刷新'; b.classList.add('active');
  }
};
document.getElementById('btnClearManual').onclick = () => { annotations = annotations.filter(a => a.source !== 'manual'); render(); renderList(); };
document.getElementById('btnClearAll').onclick = () => { annotations = []; selectedId = null; render(); renderList(); };

document.getElementById('btnSaveServer').onclick = async () => {
  if (!rawImageB64) return;
  const msg = document.getElementById('saveMsg');
  msg.textContent = '保存中...';
  try {
    const resp = await fetch('/api/save_annotation', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        camera: document.getElementById('camSel').value,
        image_b64: rawImageB64,
        width: imgW, height: imgH,
        annotations: annotations,
      }),
    });
    const d = await resp.json();
    if (!d.ok) throw new Error(d.error || 'save failed');
    msg.textContent = `已保存: ${d.json_path} (+ .jpg / .txt)`;
  } catch (err) {
    msg.textContent = '保存失败: ' + err.message;
  }
};

document.getElementById('btnExportJson').onclick = () => {
  const payload = {
    camera: document.getElementById('camSel').value,
    width: imgW, height: imgH,
    timestamp: new Date().toISOString(),
    annotations: annotations,
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], {type: 'application/json'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `sam3_ann_${Date.now()}.json`;
  a.click();
};

document.getElementById('btnExportPng').onclick = () => {
  const a = document.createElement('a');
  a.href = cv.toDataURL('image/png');
  a.download = `sam3_vis_${Date.now()}.png`;
  a.click();
};

// 页面打开自动拉取一帧
captureAndDetect();
</script>
</body>
</html>
"""


def classify_toy_label(bgr, bbox_xyxy, fallback_prompt: str, cam: str = "head_left") -> str:
    # 头部视野内优先结合三格托盘分区（左=蓝色小牛 / 中=红色小虎 / 右=黄色小鸡），彻底解决小鸡蓝蛋壳误判！
    if cam == "head_left" and bgr is not None:
        cx = 0.5 * (float(bbox_xyxy[0]) + float(bbox_xyxy[2]))
        cy = 0.5 * (float(bbox_xyxy[1]) + float(bbox_xyxy[3]))
        if 380.0 <= cy <= 720.0:
            if 200.0 <= cx < 412.0:
                return "blue_cow"
            if 412.0 <= cx < 592.0:
                return "red_tiger"
            if 592.0 <= cx <= 900.0:
                return "yellow_chick"
    scores = {
        "blue_cow": color_match_ratio(bgr, bbox_xyxy, "blue"),
        "red_tiger": color_match_ratio(bgr, bbox_xyxy, "red"),
        "yellow_chick": color_match_ratio(bgr, bbox_xyxy, "yellow"),
    }
    best_lbl, best_val = max(scores.items(), key=lambda kv: kv[1])
    return best_lbl if best_val > 0.0 else fallback_prompt


def query_sam3(sam3_url: str, img_b64: str, prompt: str, cam_id: str, score_thresh: float):
    req = urllib.request.Request(
        f"{sam3_url.rstrip('/')}/v1/segment",
        data=json.dumps({
            "image_b64": img_b64,
            "text_prompt": prompt,
            "task_id": "viewer",
            "frame_id": f"v_{int(time.monotonic()*1000)}",
            "camera_id": cam_id,
            "return_mask": False,
            "score_thresh": score_thresh,
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    parser = argparse.ArgumentParser(description="Galbot G1 SAM 3 实时视觉查看与标注 Web 工作台")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8890)
    parser.add_argument("--sam3-url", default="http://192.168.31.37:8001")
    parser.add_argument("--save-dir", default="/home/galbot/g1_tools/sam3_annotations")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    robot = GalbotRobot()
    assert robot.init({SensorType.HEAD_LEFT_CAMERA, SensorType.LEFT_ARM_CAMERA}), "GalbotRobot init failed"
    time.sleep(1.0)
    cam_lock = threading.Lock()

    def grab_bgr(cam_name: str):
        sensor = SensorType.LEFT_ARM_CAMERA if cam_name == "left_hand" else SensorType.HEAD_LEFT_CAMERA
        with cam_lock:
            pkt = robot.get_rgb_data(sensor)
        return decode_bgr(pkt)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def _send_json(self, code: int, obj: dict):
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/" or self.path.startswith("/?"):
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif self.path == "/api/health":
                self._send_json(200, {"ok": True, "service": "sam3_live_viewer", "sam3_url": args.sam3_url})
            else:
                self._send_json(404, {"ok": False, "error": "not found"})

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8")) if ln > 0 else {}

            if self.path == "/api/detect":
                try:
                    t0 = time.monotonic()
                    cam = str(body.get("camera", "head_left"))
                    prompts_raw = str(body.get("prompts", "basket, toy"))
                    prompts = [p.strip() for p in prompts_raw.split(",") if p.strip()] or ["toy"]
                    score_thresh = float(body.get("score_thresh", 0.35))
                    auto_color = bool(body.get("auto_color", True))

                    bgr = grab_bgr(cam)
                    if bgr is None:
                        return self._send_json(503, {"ok": False, "error": f"camera {cam} frame unavailable"})
                    h, w = bgr.shape[:2]
                    ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                    if not ok:
                        return self._send_json(500, {"ok": False, "error": "jpeg encode failed"})
                    img_b64 = base64.b64encode(enc.tobytes()).decode("ascii")

                    detections = []
                    for p in prompts:
                        res = query_sam3(args.sam3_url, img_b64, p, cam, score_thresh)
                        for c in res.get("candidates", []):
                            lbl = p
                            if auto_color and p.lower() in ("toy", "plush toy", "object"):
                                lbl = classify_toy_label(bgr, c["bbox_xyxy"], p, cam=cam)
                            detections.append({
                                "label": lbl,
                                "prompt": p,
                                "score": float(c["score"]),
                                "bbox_xyxy": [round(float(v), 1) for v in c["bbox_xyxy"]],
                            })
                    total_ms = round((time.monotonic() - t0) * 1000.0, 1)
                    return self._send_json(200, {
                        "ok": True,
                        "camera": cam,
                        "width": w,
                        "height": h,
                        "total_ms": total_ms,
                        "image_b64": img_b64,
                        "detections": detections,
                    })
                except Exception as exc:
                    return self._send_json(500, {"ok": False, "error": str(exc)})

            if self.path == "/api/save_annotation":
                try:
                    ts = time.strftime("%Y%m%d_%H%M%S")
                    cam = str(body.get("camera", "head_left"))
                    img_b64 = str(body.get("image_b64", ""))
                    w = int(body.get("width", 1280))
                    h = int(body.get("height", 992))
                    anns = body.get("annotations", [])
                    stem = os.path.join(args.save_dir, f"{ts}_{cam}")
                    jpg_path = stem + ".jpg"
                    json_path = stem + ".json"
                    txt_path = stem + ".txt"

                    with open(jpg_path, "wb") as f:
                        f.write(base64.b64decode(img_b64))
                    with open(json_path, "w", encoding="utf-8") as f:
                        json.dump({"camera": cam, "width": w, "height": h, "annotations": anns}, f, ensure_ascii=False, indent=2)
                    # 同时导出 YOLO 格式 txt（label cx cy bw bh）
                    cls_map = {"blue_cow": 0, "red_tiger": 1, "yellow_chick": 2, "basket": 3}
                    lines = []
                    for a in anns:
                        x1, y1, x2, y2 = [float(v) for v in a["bbox"]]
                        cid = cls_map.get(a.get("label", ""), 99)
                        cx = ((x1 + x2) / 2.0) / max(1, w)
                        cy = ((y1 + y2) / 2.0) / max(1, h)
                        bw = (x2 - x1) / max(1, w)
                        bh = (y2 - y1) / max(1, h)
                        lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} # {a.get('label', '')}")
                    with open(txt_path, "w", encoding="utf-8") as f:
                        f.write("\n".join(lines) + ("\n" if lines else ""))
                    return self._send_json(200, {"ok": True, "jpg_path": jpg_path, "json_path": json_path, "txt_path": txt_path})
                except Exception as exc:
                    return self._send_json(500, {"ok": False, "error": str(exc)})

            return self._send_json(404, {"ok": False, "error": "not found"})

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[sam3_live_viewer] Listening on http://{args.host}:{args.port} (SAM3={args.sam3_url})", flush=True)

    def _on_sig(sig, frame):
        threading.Thread(target=server.shutdown, daemon=True).start()
    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    try:
        server.serve_forever()
    finally:
        server.server_close()
        robot.request_shutdown()
        robot.wait_for_shutdown()
        robot.destroy()


if __name__ == "__main__":
    main()
