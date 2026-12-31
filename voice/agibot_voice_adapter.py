#!/usr/bin/env python3
"""
Unified AgiBot (智元) Voice Adapter for PC Voice Console & Reception Adapter
=============================================================================
Connects to 192.168.31.37:8013 (agibot_voice_bridge_37.py), backed by:
  - ASR: SenseVoiceSmall (/asr/sensevoice) & Streaming Paraformer (/asr/paraformer/stream)
  - TTS: CosyVoice-300M-SFT (/tts/cosyvoice)
"""
from __future__ import annotations

import io
import json
import os
import time
import urllib.error
import urllib.request
import uuid
import wave
from typing import Optional

DEFAULT_AGIBOT_BRIDGE = os.getenv("AGIBOT_VOICE_BRIDGE_URL", "http://192.168.31.37:8013").rstrip("/")
DEFAULT_COSYVOICE_SPK = os.getenv("AGIBOT_COSYVOICE_SPK_ID", "中文男")
DEFAULT_COSYVOICE_SPEED = float(os.getenv("AGIBOT_COSYVOICE_SPEED", "1.05"))
DEFAULT_TIMEOUT = float(os.getenv("AGIBOT_VOICE_TIMEOUT", "25.0"))

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _wav_to_pcm16k_bytes(wav_or_pcm: bytes) -> bytes:
    if len(wav_or_pcm) >= 12 and wav_or_pcm[:4] == b"RIFF" and wav_or_pcm[8:12] == b"WAVE":
        with wave.open(io.BytesIO(wav_or_pcm), "rb") as wf:
            return wf.readframes(wf.getnframes())
    return wav_or_pcm


def _post_raw(url: str, data: bytes, headers: Optional[dict] = None, timeout: float = DEFAULT_TIMEOUT) -> bytes:
    hdrs = {"Content-Type": "application/octet-stream"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdrs, method="POST")
    with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
        return resp.read()


def _post_json(url: str, payload: dict, timeout: float = DEFAULT_TIMEOUT) -> bytes:
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=raw,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
        return resp.read()


def _get_json(url: str, timeout: float = 3.0) -> dict:
    req = urllib.request.Request(url, method="GET")
    with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


class AgiBotASRClient:
    """Client for AgiBot-encapsulated SenseVoiceSmall & Streaming Paraformer."""

    def __init__(self, bridge_base: Optional[str] = None):
        self.bridge_base = (bridge_base or DEFAULT_AGIBOT_BRIDGE).rstrip("/")

    def health(self) -> dict:
        try:
            d = _get_json(f"{self.bridge_base}/health", timeout=3.0)
            return {
                "ok": bool(d.get("asr")),
                "sensevoice": bool(d.get("sensevoice")),
                "paraformer_stream": bool(d.get("paraformer_stream")),
                "backend": d.get("backend", "agibot_x2"),
            }
        except Exception as exc:
            return {"ok": False, "sensevoice": False, "paraformer_stream": False, "error": str(exc)}

    def transcribe_sensevoice(self, wav_16k: bytes) -> str:
        raw = _post_raw(f"{self.bridge_base}/asr/sensevoice", wav_16k, timeout=DEFAULT_TIMEOUT)
        data = json.loads(raw.decode("utf-8", errors="replace"))
        return str(data.get("text") or "").strip()

    def send_stream_chunk(self, event_id: str, pcm_16k_chunk: bytes, is_end: bool = False) -> dict:
        raw = _post_raw(
            f"{self.bridge_base}/asr/paraformer/stream",
            pcm_16k_chunk,
            headers={"X-Event-Id": event_id, "X-Is-End": "true" if is_end else "false"},
            timeout=DEFAULT_TIMEOUT,
        )
        return json.loads(raw.decode("utf-8", errors="replace"))

    def transcribe_paraformer_stream(self, wav_16k: bytes, chunk_ms: int = 300) -> str:
        pcm = _wav_to_pcm16k_bytes(wav_16k)
        if not pcm:
            return ""
        event_id = f"pf-{uuid.uuid4().hex[:12]}"
        # 16000 Hz * 2 bytes/sample = 32 bytes/ms
        step = max(3200, int(chunk_ms * 32))
        if step % 2 == 1:
            step += 1
        offset = 0
        total = len(pcm)
        last_res: dict = {}
        while offset < total:
            nxt = min(total, offset + step)
            is_end = nxt >= total
            last_res = self.send_stream_chunk(event_id, pcm[offset:nxt], is_end=is_end)
            offset = nxt
        return str(last_res.get("text") or "").strip()

    def transcribe(self, wav_16k: bytes, engine: str = "sensevoice") -> str:
        eng = (engine or "sensevoice").lower()
        if eng in ("paraformer", "paraformer_stream", "stream"):
            try:
                return self.transcribe_paraformer_stream(wav_16k)
            except Exception as exc:
                print(f"[AgiBotASR] Paraformer stream failed ({exc}) -> fallback SenseVoiceSmall", flush=True)
                return self.transcribe_sensevoice(wav_16k)
        try:
            return self.transcribe_sensevoice(wav_16k)
        except Exception as exc:
            print(f"[AgiBotASR] SenseVoiceSmall failed ({exc}) -> fallback Paraformer stream", flush=True)
            return self.transcribe_paraformer_stream(wav_16k)


class AgiBotTTSClient:
    """Client for AgiBot-encapsulated CosyVoice-300M-SFT."""

    def __init__(
        self,
        bridge_base: Optional[str] = None,
        speaker: Optional[str] = None,
        speed: Optional[float] = None,
    ):
        self.bridge_base = (bridge_base or DEFAULT_AGIBOT_BRIDGE).rstrip("/")
        self.speaker = speaker or DEFAULT_COSYVOICE_SPK
        self.speed = float(speed if speed is not None else DEFAULT_COSYVOICE_SPEED)

    def health(self) -> dict:
        try:
            d = _get_json(f"{self.bridge_base}/health", timeout=3.0)
            return {
                "ok": bool(d.get("tts")),
                "cosyvoice": bool(d.get("cosyvoice")),
                "speaker": self.speaker,
                "backend": d.get("backend", "agibot_x2"),
            }
        except Exception as exc:
            return {"ok": False, "cosyvoice": False, "speaker": self.speaker, "error": str(exc)}

    def synthesize_wav(
        self,
        text: str,
        speaker: Optional[str] = None,
        speed: Optional[float] = None,
    ) -> bytes:
        clean = (text or "").strip()
        if not clean:
            return b""
        payload = {
            "text": clean,
            "speaker": speaker or self.speaker,
            "speed": float(speed if speed is not None else self.speed),
        }
        last_exc: Optional[Exception] = None
        for attempt in range(3):
            try:
                wav_bytes = _post_json(f"{self.bridge_base}/tts/cosyvoice", payload, timeout=60.0)
                if len(wav_bytes) >= 44 and wav_bytes[:4] == b"RIFF":
                    return wav_bytes
                raise ValueError(f"Invalid WAV response len={len(wav_bytes)}")
            except Exception as exc:
                last_exc = exc
                if attempt < 2:
                    time.sleep(0.25)
        raise RuntimeError(f"AgiBot CosyVoice-300M-SFT failed after 3 tries: {last_exc}")

    def iter_pcm_stream(
        self,
        text: str,
        speaker: Optional[str] = None,
        speed: Optional[float] = None,
        chunk_size: int = 4096,
    ):
        """Yield raw 16kHz mono s16le PCM chunks as soon as CosyVoice generates them."""
        clean = (text or "").strip()
        if not clean:
            return
        payload = json.dumps(
            {
                "text": clean,
                "speaker": speaker or self.speaker,
                "speed": float(speed if speed is not None else self.speed),
            },
            ensure_ascii=False,
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.bridge_base}/tts/cosyvoice/stream",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with _NO_PROXY_OPENER.open(req, timeout=60.0) as resp:
            while True:
                buf = resp.read(chunk_size)
                if not buf:
                    break
                yield buf
