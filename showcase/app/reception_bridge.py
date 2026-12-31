"""Integrated Reception & Voice Bridge for G1 Operator Console (:8765/operator).

Supports BOTH:
  1. Remote 192.168.31.37 USB Wireless Microphone (ALSA -> HTTP PCM -> VAD -> :8788)
     — Zero browser mic dependency, works identically from ANY control PC/laptop!
  2. Local PC browser microphone (WebAudio -> /api/v1/reception/audio_turn -> :8788)
"""
from __future__ import annotations

import asyncio
import io
import json
import math
import os
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import wave
from collections import deque
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Body, HTTPException, Query, Request
from fastapi.responses import JSONResponse

VOICE_BACKEND_URL = os.getenv("VOICE_BACKEND_URL", "http://127.0.0.1:8788").rstrip("/")
REMOTE_BRIDGE_URL = os.getenv("AGIBOT_VOICE_BRIDGE_URL", "http://192.168.31.37:8013").rstrip("/")
_ROOT = Path(__file__).resolve().parent.parent


def _find_voice_script() -> Path | None:
    candidates = []
    env_p = os.getenv("VOICE_SCRIPT_PATH", "").strip()
    if env_p:
        candidates.append(Path(env_p))
    candidates.extend([
        _ROOT.parent / "voice" / "pc_mic_robot_speaker.py",
        _ROOT.parent / "Voice" / "pc_mic_robot_speaker.py",
    ])
    for p in candidates:
        if p.is_file():
            return p
    return None


def _http_json(method: str, url: str, payload: dict[str, Any] | None = None, timeout: float = 2.0) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="ignore")
            return resp.status, (json.loads(raw) if raw.strip() else {})
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="ignore")
        try:
            body = json.loads(raw) if raw.strip() else {"detail": str(exc)}
        except Exception:
            body = {"detail": raw[:300] or str(exc)}
        return exc.code, body


def _check_voice_backend(timeout: float = 1.2) -> dict[str, Any] | None:
    try:
        code, body = _http_json("GET", f"{VOICE_BACKEND_URL}/api/state", timeout=timeout)
        if code == 200 and isinstance(body, dict):
            return body
    except Exception:
        pass
    return None


def _ensure_voice_backend_started() -> tuple[bool, str]:
    if _check_voice_backend(timeout=1.0) is not None:
        return True, "already_running"
    script = _find_voice_script()
    if script is None:
        return False, "未找到 pc_mic_robot_speaker.py，请检查 VOICE_SCRIPT_PATH"
    log_path = _ROOT / "data" / "reception_voice_backend.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("HALO_BASE", "http://127.0.0.1:8765")
    creationflags = 0
    if os.name == "nt":
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) | getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
    with open(log_path, "ab") as log_f:
        subprocess.Popen(
            [sys.executable, str(script)],
            cwd=str(script.parent),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log_f,
            stderr=log_f,
            creationflags=creationflags,
        )
    deadline = time.monotonic() + 14.0
    while time.monotonic() < deadline:
        if _check_voice_backend(timeout=0.8) is not None:
            return True, "spawned"
        time.sleep(0.35)
    return False, f"语音后端(:8788)启动超时，请查看日志 {log_path}"


def _pcm16_to_wav(pcm_bytes: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def _rms_s16le(pcm_bytes: bytes) -> float:
    n = len(pcm_bytes) // 2
    if n <= 0:
        return 0.0
    samples = struct.unpack(f"<{n}h", pcm_bytes[: n * 2])
    acc = 0.0
    for s in samples:
        v = s / 32768.0
        acc += v * v
    return math.sqrt(acc / n)


class _Remote37MicWorker:
    """Streams 16kHz PCM from 192.168.31.37:8013/mic/pcm_stream, runs VAD, and posts WAV turns to :8788."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop_ev = threading.Event()
        self._thread: threading.Thread | None = None
        self.active = False
        self.device = "auto"
        self.resolved_device = ""
        self.rms = 0.0
        self.status_text = "待机"
        self.min_rms = 0.240
        self._sending = False
        self._robot_speaking = False
        self._mute_until = 0.0

    def set_min_rms(self, value: float) -> float:
        clamped = max(0.05, min(0.70, float(value)))
        self.min_rms = clamped
        return clamped

    def start(self, device: str = "auto", min_rms: float | None = None) -> None:
        self.stop()
        with self._lock:
            self.device = (device or "auto").strip()
            if min_rms is not None:
                self.min_rms = max(0.05, min(0.70, float(min_rms)))
            self._stop_ev.clear()
            self.active = True
            self.rms = 0.0
            self.status_text = "连接37无线麦..."
            self._thread = threading.Thread(target=self._run_loop, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop_ev.set()
        t = self._thread
        if t and t.is_alive():
            t.join(timeout=2.5)
        with self._lock:
            self.active = False
            self.rms = 0.0
            self.status_text = "待机"
            self._thread = None

    def _poll_speaking(self) -> None:
        st = _check_voice_backend(timeout=0.7)
        if not st:
            return
        now_speak = bool(st.get("speaking") or (isinstance(st.get("state"), dict) and st["state"].get("speaking")))
        if self._robot_speaking and not now_speak:
            self._mute_until = time.monotonic() + 0.45
        self._robot_speaking = now_speak

    def _dispatch_utterance(self, pcm_bytes: bytes) -> None:
        self._sending = True
        self.status_text = "识别推理中..."
        try:
            wav_bytes = _pcm16_to_wav(pcm_bytes, 16000)
            qs = urllib.parse.urlencode({
                "barge_in": "1",
                "engine": "sensevoice",
                "min_rms": f"{self.min_rms:.3f}",
            })
            req = urllib.request.Request(
                f"{VOICE_BACKEND_URL}/api/audio_turn?{qs}",
                data=wav_bytes,
                headers={"Content-Type": "audio/wav"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=45.0) as resp:
                raw = resp.read().decode("utf-8", errors="ignore")
                data = json.loads(raw) if raw.strip() else {}
            act = str(data.get("action") or "")
            if act in ("order_locked_live", "order_locked_live_basket"):
                self.status_text = "已锁单执行中"
            elif data.get("ok") is False:
                self.status_text = "37无线麦监听中"
            else:
                self.status_text = "播报中 · 37麦监听"
        except Exception:
            self.status_text = "37无线麦监听中"
        finally:
            self._sending = False

    def _run_loop(self) -> None:
        pre_roll: deque[bytes] = deque(maxlen=12)
        speech_chunks: list[bytes] = []
        in_speech = False
        speech_start = 0.0
        last_voice = 0.0
        last_poll = 0.0

        while not self._stop_ev.is_set():
            qs = urllib.parse.urlencode({"device": self.device, "rate": "16000"})
            url = f"{REMOTE_BRIDGE_URL}/mic/pcm_stream?{qs}"
            try:
                req = urllib.request.Request(url, method="GET")
                with urllib.request.urlopen(req, timeout=6.0) as resp:
                    self.resolved_device = resp.headers.get("X-Mic-Device", self.device)
                    self.status_text = "37无线麦监听中"
                    pre_roll.clear()
                    speech_chunks.clear()
                    in_speech = False
                    while not self._stop_ev.is_set():
                        chunk = resp.read(2048)
                        if not chunk:
                            break
                        now = time.monotonic()
                        if now - last_poll >= 0.25:
                            last_poll = now
                            self._poll_speaking()

                        rms = _rms_s16le(chunk)
                        self.rms = rms
                        if self._sending:
                            continue
                        barge_thresh = max(0.36, self.min_rms * 1.8)
                        eff_thresh = barge_thresh if self._robot_speaking else self.min_rms
                        if now < self._mute_until and rms < barge_thresh:
                            continue

                        pre_roll.append(chunk)
                        if rms >= eff_thresh:
                            if not in_speech:
                                in_speech = True
                                speech_start = now
                                speech_chunks = list(pre_roll)
                                self.status_text = "采集人声..."
                                # 不在首帧 64ms 就盲目发 /api/interrupt（极易因扬声器回声或碰麦把机器人正在说的话截断）；
                                # 交由后端 ASR 确认是真实非回声人声后再精确打断。
                            else:
                                speech_chunks.append(chunk)
                            last_voice = now
                            if now - speech_start > 12.0:
                                payload = b"".join(speech_chunks)
                                speech_chunks = []
                                in_speech = False
                                threading.Thread(target=self._dispatch_utterance, args=(payload,), daemon=True).start()
                        elif in_speech:
                            speech_chunks.append(chunk)
                            if now - last_voice > 0.55:
                                if now - speech_start >= 0.14:
                                    payload = b"".join(speech_chunks)
                                    speech_chunks = []
                                    in_speech = False
                                    threading.Thread(target=self._dispatch_utterance, args=(payload,), daemon=True).start()
                                else:
                                    speech_chunks = []
                                    in_speech = False
                                    self.status_text = "37无线麦监听中"
            except Exception:
                if self._stop_ev.is_set():
                    break
                self.rms = 0.0
                self.status_text = "37麦重连中..."
                self._stop_ev.wait(1.5)


_REMOTE_MIC = _Remote37MicWorker()


def install_reception(api: APIRouter) -> None:
    @api.get("/reception/remote_mics")
    async def reception_remote_mics():
        try:
            code, body = await asyncio.to_thread(_http_json, "GET", f"{REMOTE_BRIDGE_URL}/mic/devices", None, 2.0)
            if code == 200 and isinstance(body, dict):
                return body
        except Exception:
            pass
        return {"ok": False, "default": None, "devices": []}

    @api.get("/reception/status")
    async def reception_status():
        st = await asyncio.to_thread(_check_voice_backend, 1.2)
        remote_info = {
            "remote_mic_active": _REMOTE_MIC.active,
            "remote_mic_device": _REMOTE_MIC.resolved_device or _REMOTE_MIC.device,
            "remote_mic_rms": round(_REMOTE_MIC.rms, 4),
            "remote_mic_status": _REMOTE_MIC.status_text,
            "min_rms": round(_REMOTE_MIC.min_rms, 3),
        }
        if st is None:
            return {
                "ok": True,
                "voice_backend_online": False,
                "motion_running": False,
                "robot_speaking": False,
                "asr_online": False,
                "llm_online": False,
                "tts_online": False,
                **remote_info,
            }
        motion = st.get("motion") if isinstance(st.get("motion"), dict) else {}
        session = st.get("state") if isinstance(st.get("state"), dict) else st
        return {
            "ok": True,
            "voice_backend_online": True,
            "motion_running": bool(motion.get("running") or motion.get("active") or motion.get("starting")),
            "robot_speaking": bool(session.get("speaking")),
            "asr_online": True,
            "llm_online": True,
            "tts_online": True,
            "state": session,
            **remote_info,
        }

    @api.post("/reception/start")
    async def reception_start(body: dict[str, Any] | None = Body(default=None)):
        payload = body or {}
        mic_source = str(payload.get("mic_source") or "local").strip()
        remote_device = str(payload.get("remote_device") or "auto").strip()

        ok, msg = await asyncio.to_thread(_ensure_voice_backend_started)
        if not ok:
            raise HTTPException(502, msg)
        motion_ok = False
        motion_msg = ""
        try:
            code, mbody = await asyncio.to_thread(_http_json, "POST", f"{VOICE_BACKEND_URL}/api/motion/start", {}, 6.0)
            motion_ok = (code == 200 and bool(mbody.get("ok", True)))
            motion_msg = str(mbody.get("message") or "")
        except Exception as exc:
            motion_msg = str(exc)

        if payload.get("min_rms") is not None:
            _REMOTE_MIC.set_min_rms(float(payload["min_rms"]))
        if mic_source == "remote_37":
            _REMOTE_MIC.start(device=remote_device)
        else:
            _REMOTE_MIC.stop()

        return {
            "ok": True,
            "voice_backend_online": True,
            "backend_launch": msg,
            "motion_started": motion_ok,
            "mic_source": mic_source,
            "remote_mic_active": _REMOTE_MIC.active,
            "min_rms": round(_REMOTE_MIC.min_rms, 3),
            "message": motion_msg or "迎宾语音与上身动作已启动",
        }

    @api.post("/reception/threshold")
    async def reception_threshold(body: dict[str, Any] = Body(...)):
        val = _REMOTE_MIC.set_min_rms(float(body.get("min_rms", _REMOTE_MIC.min_rms)))
        return {"ok": True, "min_rms": round(val, 3)}

    @api.post("/reception/mic_switch")
    async def reception_mic_switch(body: dict[str, Any] = Body(...)):
        mic_source = str(body.get("mic_source") or "local").strip()
        remote_device = str(body.get("remote_device") or "auto").strip()
        if body.get("min_rms") is not None:
            _REMOTE_MIC.set_min_rms(float(body["min_rms"]))
        if mic_source == "remote_37":
            _REMOTE_MIC.start(device=remote_device)
        else:
            _REMOTE_MIC.stop()
        return {"ok": True, "mic_source": mic_source, "remote_mic_active": _REMOTE_MIC.active, "min_rms": round(_REMOTE_MIC.min_rms, 3)}

    @api.post("/reception/stop")
    async def reception_stop():
        _REMOTE_MIC.stop()
        st = await asyncio.to_thread(_check_voice_backend, 1.0)
        if st is None:
            return {"ok": True, "message": "迎宾服务未运行"}
        try:
            await asyncio.to_thread(_http_json, "POST", f"{VOICE_BACKEND_URL}/api/interrupt", {}, 2.0)
        except Exception:
            pass
        try:
            await asyncio.to_thread(_http_json, "POST", f"{VOICE_BACKEND_URL}/api/motion/stop", {}, 8.0)
        except Exception:
            pass
        return {"ok": True, "message": "已停止迎宾语音与上身动作"}

    @api.post("/reception/interrupt")
    async def reception_interrupt():
        try:
            code, body = await asyncio.to_thread(_http_json, "POST", f"{VOICE_BACKEND_URL}/api/interrupt", {}, 2.5)
            return JSONResponse(status_code=code, content=body)
        except Exception as exc:
            return JSONResponse(status_code=502, content={"ok": False, "detail": str(exc)})

    @api.post("/reception/audio_turn")
    async def reception_audio_turn(
        request: Request,
        barge_in: str = Query("1"),
        engine: str = Query("sensevoice"),
        min_rms: str = Query("0.200"),
    ):
        wav_bytes = await request.body()
        if not wav_bytes or len(wav_bytes) < 64:
            return JSONResponse(status_code=400, content={"ok": False, "detail": "音频为空"})
        qs = urllib.parse.urlencode({"barge_in": barge_in, "engine": engine, "min_rms": min_rms})
        url = f"{VOICE_BACKEND_URL}/api/audio_turn?{qs}"

        def _forward():
            req = urllib.request.Request(
                url,
                data=wav_bytes,
                headers={"Content-Type": "audio/wav"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=45.0) as resp:
                    raw = resp.read().decode("utf-8", errors="ignore")
                    return resp.status, (json.loads(raw) if raw.strip() else {"ok": True})
            except urllib.error.HTTPError as exc:
                raw = exc.read().decode("utf-8", errors="ignore")
                try:
                    return exc.code, json.loads(raw)
                except Exception:
                    return exc.code, {"ok": False, "detail": raw[:300] or str(exc)}

        try:
            code, body = await asyncio.to_thread(_forward)
            return JSONResponse(status_code=code, content=body)
        except Exception as exc:
            return JSONResponse(status_code=502, content={"ok": False, "detail": f"语音后端不可达: {exc}"})
