#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SAM 3 独立视觉感知 HTTP 服务（部署在 192.168.31.37，强制绑定 GPU 0，端口 8001）
依据《Galbot G1 + SAM 3 + Qwen 32B + π0.5 自主抓取系统技术实现方案》第 6 节实现。

特点：
1. 零额外 Web 框架依赖（纯 Python 标准库 ThreadingHTTPServer），直接运行在已验证的
   /home/user/sam3-deploy/venv 环境中（torch 2.7.1+cu128 + sam3）。
2. 模型仅在启动时加载一次（BF16 autocast + inference_mode），通过全局互斥锁防止
   Sam3Processor 内部状态并发交叉污染。
3. 同时支持：
   - GET  /health       健康与显存状态检查
   - POST /v1/segment   支持 JSON (image_b64 + text_prompt) 及 multipart/form-data (curl -F)
"""

import argparse
import base64
import email.parser
import io
import json
import os
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch
from PIL import Image
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model

DEFAULT_BPE_PATH = "/home/user/sam3-deploy/sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz"
DEFAULT_CKPT_PATH = "/home/user/sam3-deploy/weights/sam3.pt"
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_IMAGE_PIXELS = 8_000_000


def _parse_multipart(content_type: str, body: bytes):
    """零依赖解析 multipart/form-data（兼容 curl -F）"""
    header = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
    msg = email.parser.BytesParser().parsebytes(header + body)
    fields = {}
    files = {}
    if not msg.is_multipart():
        return fields, files
    for part in msg.get_payload():
        disp = part.get("Content-Disposition", "")
        name = part.get_param("name", header="content-disposition")
        filename = part.get_param("filename", header="content-disposition")
        payload = part.get_payload(decode=True) or b""
        if not name:
            continue
        if filename is not None:
            files[name] = payload
        else:
            fields[name] = payload.decode("utf-8", errors="replace")
    return fields, files


def main():
    parser = argparse.ArgumentParser(description="Galbot G1 SAM 3 独立视觉分割服务 (GPU 0)")
    parser.add_argument("--host", default="0.0.0.0", help="监听地址（默认 0.0.0.0）")
    parser.add_argument("--port", type=int, default=8001, help="监听端口（默认 8001）")
    parser.add_argument("--bpe-path", default=DEFAULT_BPE_PATH, help="SAM 3 BPE 词表路径")
    parser.add_argument("--checkpoint", default=DEFAULT_CKPT_PATH, help="SAM 3 权重路径")
    parser.add_argument("--default-score-th", type=float, default=0.35, help="默认候选置信度过滤阈值")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，拒绝启动 SAM 3 服务")

    dev_name = torch.cuda.get_device_name(0)
    dev_cap = torch.cuda.get_device_capability(0)
    use_bf16 = torch.cuda.is_bf16_supported()
    print(
        f"[sam3_service] Loading SAM 3 on cuda:0 ({dev_name}, sm_{dev_cap[0]}{dev_cap[1]}, bf16={use_bf16}) "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}",
        flush=True,
    )

    t0 = time.monotonic()
    model = build_sam3_image_model(
        bpe_path=args.bpe_path,
        checkpoint_path=args.checkpoint,
        load_from_HF=False,
    )
    processor = Sam3Processor(model)
    infer_lock = threading.Lock()
    dtype = torch.bfloat16 if use_bf16 else torch.float16

    # 预热一次空图，消除首次真机调用冷启动抖动
    dummy = Image.new("RGB", (640, 480), color=(0, 0, 0))
    with infer_lock, torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
        st = processor.set_image(dummy)
        _ = processor.set_text_prompt(state=st, prompt="object")
    torch.cuda.synchronize()
    peak_mib = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
    print(
        f"[sam3_service] Ready in {time.monotonic() - t0:.1f}s | peak_vram={peak_mib:.1f} MiB | "
        f"listening on http://{args.host}:{args.port}",
        flush=True,
    )

    def run_segment(raw_bytes: bytes, text_prompt: str, task_id: str, frame_id: str,
                    camera_id: str, return_mask: bool, score_th: float):
        if len(raw_bytes) > MAX_IMAGE_BYTES:
            return 413, {"ok": False, "error": "Image too large (>8MB)"}
        prompt = text_prompt.strip()
        if not prompt or len(prompt) > 120:
            return 422, {"ok": False, "error": "Invalid SAM text prompt"}
        try:
            rgb = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            if rgb.width * rgb.height > MAX_IMAGE_PIXELS:
                raise ValueError("Image dimensions too large")
        except Exception as exc:
            return 422, {"ok": False, "error": f"Invalid image: {exc}"}

        t_inf0 = time.monotonic()
        with infer_lock, torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
            state = processor.set_image(rgb)
            result = processor.set_text_prompt(state=state, prompt=prompt)
            masks = result["masks"].detach().float().cpu().numpy()
            boxes = result["boxes"].detach().float().cpu().numpy()
            scores = result["scores"].detach().float().cpu().numpy()
        inf_ms = (time.monotonic() - t_inf0) * 1000.0

        img_area = float(max(1, rgb.width * rgb.height))
        candidates = []
        for i, (mask, box, score) in enumerate(zip(masks, boxes, scores)):
            sc = float(score)
            if sc < score_th:
                continue
            m2d = np.asarray(mask).squeeze()
            if m2d.shape != (rgb.height, rgb.width):
                continue
            m_bool = m2d > 0.5
            mask_area = int(m_bool.sum())
            x1, y1, x2, y2 = [float(v) for v in box]
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)

            cand = {
                "candidate_id": f"{frame_id}_{i}",
                "bbox_xyxy": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                "center_xy": [round(cx, 1), round(cy, 1)],
                "score": round(sc, 4),
                "mask_pixels": mask_area,
                "area_ratio": round(mask_area / img_area, 5),
            }
            if return_mask:
                buf = io.BytesIO()
                Image.fromarray(m_bool.astype(np.uint8) * 255).save(buf, format="PNG")
                cand["mask_png_base64"] = base64.b64encode(buf.getvalue()).decode("ascii")
            candidates.append(cand)

        candidates.sort(key=lambda c: c["score"], reverse=True)
        return 200, {
            "ok": True,
            "task_id": task_id,
            "frame_id": frame_id,
            "camera_id": camera_id,
            "text_prompt": prompt,
            "image_width": rgb.width,
            "image_height": rgb.height,
            "inference_ms": round(inf_ms, 2),
            "candidates": candidates,
        }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            return

        def _send_json(self, code: int, obj: dict):
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                cur_mib = torch.cuda.memory_allocated() / (1024.0 ** 2)
                max_mib = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
                self._send_json(200, {
                    "ok": True,
                    "status": "ready",
                    "model": "sam3",
                    "device": dev_name,
                    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                    "allocated_vram_mib": round(cur_mib, 1),
                    "peak_vram_mib": round(max_mib, 1),
                })
            else:
                self._send_json(404, {"ok": False, "error": "not found"})

        def do_POST(self):
            if self.path != "/v1/segment":
                self._send_json(404, {"ok": False, "error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if length <= 0 or length > (MAX_IMAGE_BYTES + 2 * 1024 * 1024):
                    self._send_json(413, {"ok": False, "error": "Payload size out of range"})
                    return
                body = self.rfile.read(length)
                ctype = self.headers.get("Content-Type", "")

                if "multipart/form-data" in ctype:
                    fields, files = _parse_multipart(ctype, body)
                    raw_img = files.get("image", b"")
                    text_prompt = fields.get("text_prompt", "")
                    task_id = fields.get("task_id", "default")
                    frame_id = fields.get("frame_id", "frame-0")
                    camera_id = fields.get("camera_id", "head_left")
                    return_mask = fields.get("return_mask", "false").lower() in ("1", "true", "yes")
                    score_th = float(fields.get("score_thresh", args.default_score_th))
                else:
                    req = json.loads(body.decode("utf-8"))
                    raw_img = base64.b64decode(req["image_b64"])
                    text_prompt = str(req.get("text_prompt", ""))
                    task_id = str(req.get("task_id", "default"))
                    frame_id = str(req.get("frame_id", "frame-0"))
                    camera_id = str(req.get("camera_id", "head_left"))
                    return_mask = bool(req.get("return_mask", False))
                    score_th = float(req.get("score_thresh", args.default_score_th))

                code, payload = run_segment(
                    raw_img, text_prompt, task_id, frame_id, camera_id, return_mask, score_th
                )
                self._send_json(code, payload)
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": str(exc)})

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True

    def _stop(*_):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
