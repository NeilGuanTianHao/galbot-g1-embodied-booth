#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PI0.5-G1 通用策略推理服务（运行在 GPU 服务器 192.168.31.37，支持任意 Studio Checkpoint）
使用与 /opt/pi05-g1/training/shadow.py 100% 一致的模型加载、分位数归一化与反归一化逻辑。

启动示例（在 192.168.31.37 上，使用 GPU 1）：
  CUDA_VISIBLE_DEVICES=1 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
  PYTHONPATH=/opt/pi05-g1:/opt/pi05-g1/openpi/src:/opt/pi05-g1/openpi/packages/openpi-client/src \
  /data/pi05-g1/environments/train/bin/python -u /data/pi05-g1/runtime/pi05_eval_server.py \
    --job d4bb2a482c0e42a3819363ad500ea15b --step 59211 --port 8099
"""

import argparse
import base64
import io
import json
import os
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cuda")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

for p in ("/opt/pi05-g1/openpi", "/opt/pi05-g1/openpi/src", "/opt/pi05-g1/openpi/packages/openpi-client/src", "/opt/pi05-g1"):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
from PIL import Image


def decode_b64_rgb224(b64_str: str) -> np.ndarray:
    raw = base64.b64decode(b64_str)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    if img.size != (224, 224):
        w, h = img.size
        ratio = min(224.0 / w, 224.0 / h)
        nw, nh = round(w * ratio), round(h * ratio)
        resized = np.asarray(img.resize((nw, nh), Image.BILINEAR), dtype=np.uint8)
        out = np.zeros((224, 224, 3), dtype=np.uint8)
        y0, x0 = (224 - nh) // 2, (224 - nw) // 2
        out[y0:y0 + nh, x0:x0 + nw] = resized
        return out
    return np.asarray(img, dtype=np.uint8)


def main():
    parser = argparse.ArgumentParser(description="PI0.5-G1 HTTP 推理服务")
    parser.add_argument("--job", required=True, help="实验 Job ID（如 d4bb2a482c0e42a3819363ad500ea15b）")
    parser.add_argument("--step", type=int, required=True, help="Checkpoint 步数（如 59211）")
    parser.add_argument("--checkpoint-dir", default="", help="可选：显式指定 checkpoint 目录，默认从 /data/pi05-g1/experiments/<job>/checkpoints/<step> 读取")
    parser.add_argument("--host", default="0.0.0.0", help="监听地址（默认 0.0.0.0）")
    parser.add_argument("--port", type=int, default=8099, help="监听端口（默认 8099）")
    parser.add_argument("--seed", type=int, default=173, help="JAX 采样随机种子")
    args = parser.parse_args()

    import jax
    from backend.core import EX, PRO, read
    from openpi import transforms
    from openpi.models import model
    from openpi.shared.nnx_utils import module_jit
    from training.runner import Batches, make

    job_dir = EX / args.job
    cfg = read(job_dir / "config.json")
    cp_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else (job_dir / "checkpoints" / str(args.step)).resolve()
    root = PRO / cfg["dataset"]

    print(f"[pi05_server] Loading job={args.job} ({cfg['name']}) step={args.step}", flush=True)
    print(f"[pi05_server] Checkpoint: {cp_dir}", flush=True)
    print(f"[pi05_server] JAX devices: {jax.devices()}", flush=True)

    ds = Batches(root, cfg["contract"], 50)
    norm_stats = ds.stats
    tasks = sorted(set(x["task"] for x in ds.meta["episodes"]))
    print(f"[pi05_server] Trained prompts ({len(tasks)}): {tasks}", flush=True)

    t0 = time.monotonic()
    net = make(cfg).model.load(model.restore_params(cp_dir / "params"), remove_extra_params=False)
    net.eval()
    sample_fn = module_jit(net.sample_actions)
    print(f"[pi05_server] Weights loaded in {time.monotonic() - t0:.1f}s. Warming up JIT...", flush=True)

    norm_tf = transforms.Normalize(norm_stats, use_quantiles=True)
    pad_tf = transforms.PadStatesAndActions(32)
    infer_lock = threading.Lock()
    key_counter = [args.seed]

    def run_infer(images_dict, state_8, prompt_str):
        t_start = time.monotonic()
        obs = {
            "image": {
                k: images_dict[v]
                for k, v in zip(model.IMAGE_KEYS, ("base", "left", "right"))
            },
            "image_mask": {k: np.bool_(True) for k in model.IMAGE_KEYS},
            "state": np.asarray(state_8, dtype=np.float32),
            "prompt": str(prompt_str),
        }
        packed = pad_tf(ds.tokenize(norm_tf(obs)))
        inputs = model.Observation.from_dict(
            jax.tree.map(lambda a: jax.device_put(np.expand_dims(a, 0)), packed)
        )
        with infer_lock:
            key = jax.random.key(key_counter[0])
            key_counter[0] += 1
            y = np.asarray(sample_fn(key, inputs))
        actions = ds.unscale(y[0, :, :8])
        dt_ms = (time.monotonic() - t_start) * 1000.0
        return actions, dt_ms

    # Warmup JIT
    dummy_imgs = {k: np.zeros((224, 224, 3), dtype=np.uint8) for k in ("base", "left", "right")}
    dummy_state = np.zeros((8,), dtype=np.float32)
    _, warm_ms = run_infer(dummy_imgs, dummy_state, tasks[0] if tasks else "Grasp with the left hand.")
    print(f"[pi05_server] JIT warmup done ({warm_ms:.1f} ms). Ready on http://{args.host}:{args.port}", flush=True)

    meta_info = {
        "ok": True,
        "job": args.job,
        "name": cfg["name"],
        "step": args.step,
        "checkpoint": str(cp_dir),
        "prompts": tasks,
        "device": str(jax.devices()[0]),
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            return

        def _json(self, obj, code=200):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._json(meta_info)
            else:
                self._json({"ok": False, "error": "not found"}, 404)

        def do_POST(self):
            if self.path != "/infer":
                self._json({"ok": False, "error": "not found"}, 404)
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                imgs = {
                    "base": decode_b64_rgb224(req["base"]),
                    "left": decode_b64_rgb224(req["left"]),
                    "right": decode_b64_rgb224(req["right"]),
                }
                state = req["state"]
                prompt = req.get("prompt") or (tasks[0] if tasks else "")
                if len(state) != 8:
                    raise ValueError(f"Expected 8-dim state, got {len(state)}")
                actions, dt_ms = run_infer(imgs, state, prompt)
                self._json({
                    "ok": True,
                    "actions": np.round(actions, 5).tolist(),
                    "inference_ms": round(dt_ms, 2),
                    "prompt": prompt,
                })
            except Exception as exc:
                self._json({"ok": False, "error": str(exc)}, 500)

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
