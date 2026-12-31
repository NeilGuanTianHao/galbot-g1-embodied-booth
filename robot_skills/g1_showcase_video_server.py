#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Galbot G1 3-Camera Live WebSocket Video Server for Intel x GALBOT Showcase (/display & /operator)
Listens on 127.0.0.1:18104/g1 (zero third-party WebSocket deps; pure asyncio RFC-6455).
Wire format matches G1Video.tsx:
  - Client sends text "next"
  - Server replies binary: struct.pack("!If", seq, skew_ms) + 1920x480 JPEG [HEAD | LEFT_ARM | RIGHT_ARM]
Read-only camera access (does NOT start any arm/base/leg controller).
"""
import asyncio
import base64
import hashlib
import json
import os
import signal
import struct
import sys
import threading
import time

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
from galbot_sdk.g1 import GalbotRobot, SensorType

HOST = "127.0.0.1"
PORT = int(os.getenv("G1_VIDEO_PORT", "18104"))
JPEG_QUALITY = int(os.getenv("G1_VIDEO_QUALITY", "75"))
TARGET_FPS = float(os.getenv("G1_VIDEO_FPS", "12.0"))

_lock = threading.Lock()
_latest_payload = None
_latest_ts = 0.0
_latest_seq = 0
_latest_bms = {"ok": False, "battery_level": None, "charging_status": None, "ts": 0.0}
_stop = False


def _decode_panel(pkt, label: str) -> np.ndarray:
    canvas = np.zeros((480, 640, 3), dtype=np.uint8)
    if pkt and pkt.get("data"):
        raw = pkt["data"]
        buf = np.frombuffer(raw, dtype=np.uint8) if isinstance(raw, (bytes, bytearray)) else np.asarray(raw, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is not None and img.size > 0:
            h, w = img.shape[:2]
            ratio = min(640.0 / w, 480.0 / h)
            nw, nh = max(1, int(round(w * ratio))), max(1, int(round(h * ratio)))
            resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
            y0, x0 = (480 - nh) // 2, (640 - nw) // 2
            canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
            return canvas
    cv2.putText(canvas, f"{label}: NO SIGNAL", (140, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (120, 140, 160), 2)
    return canvas


def _capture_loop():
    global _latest_payload, _latest_ts, _latest_seq
    sensors = [
        (SensorType.HEAD_LEFT_CAMERA, "HEAD"),
        (SensorType.LEFT_ARM_CAMERA, "LEFT WRIST"),
        (SensorType.RIGHT_ARM_CAMERA, "RIGHT WRIST"),
    ]
    r = GalbotRobot()
    if not r.init({s for s, _ in sensors}):
        print("[g1_video] GalbotRobot.init failed!", flush=True)
        return
    print(f"[g1_video] 3 cameras initialized! Streaming on ws://{HOST}:{PORT}/g1 @ {TARGET_FPS:.0f} FPS", flush=True)
    interval = 1.0 / max(1.0, TARGET_FPS)
    seq = 0
    last_bms_poll = 0.0
    try:
        time.sleep(0.5)
        while not _stop:
            t0 = time.monotonic()
            if (t0 - last_bms_poll) >= 3.0:
                last_bms_poll = t0
                try:
                    b = r.get_bms_information() or {}
                    lvl = b.get("battery_level")
                    chg = b.get("charging_status")
                    with _lock:
                        _latest_bms["ok"] = lvl is not None
                        _latest_bms["battery_level"] = round(float(lvl), 1) if lvl is not None else None
                        _latest_bms["charging_status"] = chg
                        _latest_bms["ts"] = time.time()
                except Exception:
                    pass
            mosaic = np.zeros((480, 1920, 3), dtype=np.uint8)
            got_any = False
            for idx, (stype, lbl) in enumerate(sensors):
                try:
                    pkt = r.get_rgb_data(stype)
                except Exception:
                    pkt = None
                if pkt and pkt.get("data"):
                    got_any = True
                mosaic[:, idx * 640 : (idx + 1) * 640] = _decode_panel(pkt, lbl)
            if got_any:
                ok, jpg = cv2.imencode(".jpg", mosaic, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                if ok:
                    seq += 1
                    skew_ms = min(18.0, (time.monotonic() - t0) * 1000.0)
                    payload = struct.pack("!If", seq, skew_ms) + jpg.tobytes()
                    with _lock:
                        _latest_payload = payload
                        _latest_ts = time.monotonic()
                        _latest_seq = seq
            dt = time.monotonic() - t0
            if dt < interval:
                time.sleep(interval - dt)
    finally:
        r.request_shutdown()
        r.wait_for_shutdown()
        r.destroy()
        print("[g1_video] Camera capture stopped cleanly.", flush=True)


def _ws_frame(opcode: int, payload: bytes) -> bytes:
    n = len(payload)
    if n < 126:
        hdr = bytes([0x80 | opcode, n])
    elif n < 65536:
        hdr = struct.pack("!BBH", 0x80 | opcode, 126, n)
    else:
        hdr = struct.pack("!BBQ", 0x80 | opcode, 127, n)
    return hdr + payload


async def _read_ws_msg(reader: asyncio.StreamReader):
    hdr = await reader.readexactly(2)
    opcode = hdr[0] & 0x0F
    masked = (hdr[1] & 0x80) != 0
    length = hdr[1] & 0x7F
    if length == 126:
        length = struct.unpack("!H", await reader.readexactly(2))[0]
    elif length == 127:
        length = struct.unpack("!Q", await reader.readexactly(8))[0]
    mask = await reader.readexactly(4) if masked else b""
    data = bytearray(await reader.readexactly(length))
    if masked:
        for i in range(length):
            data[i] ^= mask[i & 3]
    return opcode, bytes(data)


async def _handle_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
    try:
        req = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=5.0)
        lines = req.decode("latin1").split("\r\n")
        req_line = lines[0] if lines else ""
        key = ""
        for ln in lines[1:]:
            if ln.lower().startswith("sec-websocket-key:"):
                key = ln.split(":", 1)[1].strip()
                break
        if not key:
            if req_line.startswith("GET /bms") or req_line.startswith("GET /status"):
                with _lock:
                    body = json.dumps(_latest_bms, ensure_ascii=False).encode("utf-8")
                hdr = (
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: application/json; charset=utf-8\r\n"
                    f"Content-Length: {len(body)}\r\n"
                    "Connection: close\r\n\r\n"
                ).encode("latin1")
                writer.write(hdr + body)
                await writer.drain()
                return
            writer.write(b"HTTP/1.1 400 Bad Request\r\n\r\n")
            await writer.drain()
            return
        accept = base64.b64encode(
            hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest()
        ).decode()
        resp = (
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
        )
        writer.write(resp.encode("latin1"))
        await writer.drain()

        last_sent_seq = -1
        while not _stop:
            opcode, data = await asyncio.wait_for(_read_ws_msg(reader), timeout=10.0)
            if opcode == 0x8:  # close
                break
            if opcode == 0x9:  # ping
                writer.write(_ws_frame(0xA, data))
                await writer.drain()
                continue
            if opcode in (0x1, 0x2):
                with _lock:
                    payload = _latest_payload
                    ts = _latest_ts
                    seq = _latest_seq
                if payload is None:
                    writer.write(_ws_frame(0x1, b"connecting"))
                elif (time.monotonic() - ts) > 1.5:
                    writer.write(_ws_frame(0x1, b"stale"))
                elif seq == last_sent_seq:
                    writer.write(_ws_frame(0x1, b"wait"))
                else:
                    last_sent_seq = seq
                    writer.write(_ws_frame(0x2, payload))
                await writer.drain()
    except Exception:
        pass
    finally:
        try:
            writer.close()
        except Exception:
            pass


async def _serve():
    srv = await asyncio.start_server(_handle_client, HOST, PORT)
    print(f"[g1_video] WebSocket server listening on ws://{HOST}:{PORT}/g1", flush=True)
    async with srv:
        while not _stop:
            await asyncio.sleep(0.5)


def main():
    global _stop
    def _on_sig(s, f):
        global _stop
        _stop = True
    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    t = threading.Thread(target=_capture_loop, daemon=True)
    t.start()
    asyncio.run(_serve())


if __name__ == "__main__":
    main()
