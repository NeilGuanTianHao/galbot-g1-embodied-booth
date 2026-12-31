#!/usr/bin/env python3
"""
AgiBot (智元) Voice Bridge Service on 192.168.31.37:8013
========================================================
Replaces legacy /data2/g1-voice-37/sensevoice_asr_service.py.
Proxies LAN requests (no token exposed outside 37) to the local AgiBot
encapsulated services in /data2/g1-x2-lab:
  - ASR (SenseVoiceSmall + Streaming Paraformer): http://127.0.0.1:18765
  - TTS (CosyVoice-300M-SFT):                     http://127.0.0.1:18093
"""
import base64
import io
import os
import re
import subprocess
import threading
import time
import wave
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import numpy as np
import requests
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response, StreamingResponse

AGIBOT_ASR_BASE = os.getenv("AGIBOT_ASR_INTERNAL_URL", "http://127.0.0.1:18765").rstrip("/")
AGIBOT_TTS_BASE = os.getenv("AGIBOT_TTS_INTERNAL_URL", "http://127.0.0.1:18093").rstrip("/")
AGIBOT_LLM_PROXY_BASE = os.getenv("AGIBOT_LLM_PROXY_INTERNAL_URL", "http://127.0.0.1:18092").rstrip("/")
AGIBOT_AUTH_FILE = os.getenv("AGIBOT_AUTH_FILE", "/data2/g1-x2-lab/state/auth")
DEFAULT_SPEAKER = os.getenv("AGIBOT_COSYVOICE_SPK_ID", "yunxi_male")
DEFAULT_SPEED = float(os.getenv("AGIBOT_COSYVOICE_SPEED", "1.10"))
# 音调提升幅度（半音，默认 +2.0 半音）与稳态大音量均衡开关
DEFAULT_PITCH_SEMITONES = float(os.getenv("AGIBOT_TTS_PITCH_SEMITONES", "0.0"))
ENABLE_TTS_DYNAUDNORM = os.getenv("AGIBOT_TTS_DYNAUDNORM", "1") != "0"


def _build_tts_af_chain(sample_rate: int = 16000, semitones: float = DEFAULT_PITCH_SEMITONES) -> str:
    """构建实时流式 FFmpeg 音频滤镜链：提升音调（保持语速不变）+ 动态响度均衡稳态大音量 + 软限幅防爆音。"""
    filters = []
    if abs(semitones) > 1e-3:
        factor = 2.0 ** (semitones / 12.0)
        inv = 1.0 / factor
        # asetrate 提调 -> aresample 回原采样率 -> atempo 抵消速度变化（纯提调不加速）
        filters.append(f"asetrate={sample_rate * factor:.2f},aresample={sample_rate},atempo={inv:.6f}")
    if ENABLE_TTS_DYNAUDNORM:
        # 150ms 短帧平滑动态响度均衡，把所有词句稳在饱满大音量（p=0.90），彻底消除时大时小
        filters.append("dynaudnorm=f=150:g=9:p=0.90:m=12:r=0.9:b=1")
        filters.append("alimiter=limit=0.95:attack=5:release=50")
    return ",".join(filters)


def _stream_pcm_through_ffmpeg(pcm_iter, sample_rate: int = 16000):
    """将裸 s16le mono PCM 流实时通过 ffmpeg 滤镜（提调+稳态大音量），零整句缓冲。"""
    af = _build_tts_af_chain(sample_rate, DEFAULT_PITCH_SEMITONES)
    if not af:
        for ck in pcm_iter:
            if ck:
                yield ck
        return
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-f", "s16le", "-ar", str(sample_rate), "-ac", "1", "-i", "pipe:0",
        "-af", af,
        "-f", "s16le", "-ar", str(sample_rate), "-ac", "1", "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def _feeder():
        try:
            assert proc.stdin is not None
            for ck in pcm_iter:
                if ck:
                    proc.stdin.write(ck)
                    proc.stdin.flush()
        except Exception:
            pass
        finally:
            try:
                if proc.stdin:
                    proc.stdin.close()
            except Exception:
                pass

    t = threading.Thread(target=_feeder, daemon=True)
    t.start()
    try:
        assert proc.stdout is not None
        while True:
            out = proc.stdout.read(4096)
            if not out:
                break
            yield out
    finally:
        try:
            if proc.stdout:
                proc.stdout.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=3)
        except Exception:
            proc.kill()
        t.join(timeout=1.0)

DOMAIN_FIXES = [
    (re.compile(r"蓝色小[刘留牛妞扭纽]"), "蓝色小牛"),
    (re.compile(r"蓝[色]?[的]?小?牛"), "蓝色小牛"),
    (re.compile(r"红色小老[虎护狐湖]"), "红色小老虎"),
    (re.compile(r"红[色]?[的]?小?老虎"), "红色小老虎"),
    (re.compile(r"黄色小[鸡机基几奇]"), "黄色小鸡"),
    (re.compile(r"黄[色]?[的]?小?鸡"), "黄色小鸡"),
    (re.compile(r"小[改盖概钙]"), "小盖"),
    (re.compile(r"[玩网完晚万]偶"), "玩偶"),
    (re.compile(r"[兰篮蓝栏]子"), "篮子"),
    (re.compile(r"银[河和合]通[用永]"), "银河通用"),
]

HOTWORD_PAIRS = [
    ("蓝色小刘", "蓝色小牛"),
    ("蓝色小留", "蓝色小牛"),
    ("红色小老狐", "红色小老虎"),
    ("红色小老护", "红色小老虎"),
    ("黄色小机", "黄色小鸡"),
    ("黄色小基", "黄色小鸡"),
    ("小改", "小盖"),
    ("小概", "小盖"),
    ("网偶", "玩偶"),
    ("完偶", "玩偶"),
    ("兰子", "篮子"),
    ("蓝子", "篮子"),
    ("银河通永", "银河通用"),
    ("心书未来", "芯枢未来"),
    ("新书未来", "芯枢未来"),
    ("芯书未来", "芯枢未来"),
    ("芯枢智能", "芯枢未来"),
]

HALLUCINATIONS = (
    "谢谢观看", "感谢收看", "请不吝点赞", "字幕由", "优优独播", "订阅频道", "谢谢大家观看"
)


def _auth_headers() -> dict:
    try:
        tok = Path(AGIBOT_AUTH_FILE).read_text(encoding="utf-8").strip()
        if tok:
            return {"Authorization": f"Bearer {tok}"}
    except Exception:
        pass
    return {}


def _clean_text(raw: str) -> str:
    txt = re.sub(r"<\|[^|]+\|>", "", raw or "").strip()
    txt = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", txt)
    for pat, rep in DOMAIN_FIXES:
        txt = pat.sub(rep, txt)
    txt = txt.strip()
    if any(h in txt for h in HALLUCINATIONS):
        return ""
    return txt


def _wav_or_pcm_to_pcm16k(raw_bytes: bytes) -> bytes:
    """Convert RIFF WAV (any rate/ch) or raw PCM16k to 16kHz mono int16 PCM."""
    if len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WAVE":
        with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
        if sw != 2:
            raise ValueError(f"Unsupported WAV sample width: {sw}")
        arr = np.frombuffer(frames, dtype=np.int16)
        if ch > 1:
            arr = arr.reshape(-1, ch).mean(axis=1).astype(np.int16)
        if sr != 16000 and arr.size > 0:
            n_out = max(1, int(round(arr.size * 16000.0 / sr)))
            xp = np.linspace(0.0, 1.0, arr.size, endpoint=False)
            xnew = np.linspace(0.0, 1.0, n_out, endpoint=False)
            arr = np.interp(xnew, xp, arr.astype(np.float32)).astype(np.int16)
        return arr.tobytes()
    return raw_bytes


def _pcm_to_wav_bytes(pcm: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


def _session() -> requests.Session:
    s = requests.Session()
    s.trust_env = False
    return s


def _seed_hotwords() -> None:
    hdrs = _auth_headers()
    try:
        with _session() as s:
            for wrong, right in HOTWORD_PAIRS:
                s.post(
                    f"{AGIBOT_ASR_BASE}/hotwords/add",
                    json={"wrong": wrong, "right": right},
                    headers=hdrs,
                    timeout=3.0,
                )
        print(f"[agibot_bridge] Seeded {len(HOTWORD_PAIRS)} booth hotwords to {AGIBOT_ASR_BASE}", flush=True)
    except Exception as exc:
        print(f"[agibot_bridge] Hotword seed warning: {exc}", flush=True)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _seed_hotwords()
    yield


app = FastAPI(title="AgiBot Voice Bridge (SenseVoiceSmall + Paraformer + CosyVoice-300M-SFT)", lifespan=lifespan)


@app.get("/health")
def health():
    hdrs = _auth_headers()
    asr_ok, tts_ok, llm_ok = False, False, False
    asr_detail, tts_detail, llm_detail = {}, {}, {}
    with _session() as s:
        try:
            r = s.get(f"{AGIBOT_ASR_BASE}/health", headers=hdrs, timeout=3.0)
            if r.ok:
                asr_detail = r.json()
                asr_ok = asr_detail.get("status") == "ok"
        except Exception as exc:
            asr_detail = {"error": str(exc)}
        try:
            r = s.get(f"{AGIBOT_TTS_BASE}/health", headers=hdrs, timeout=3.0)
            if r.ok:
                tts_detail = r.json()
                tts_ok = tts_detail.get("status") == "ok"
        except Exception as exc:
            tts_detail = {"error": str(exc)}
        try:
            r = s.get(f"{AGIBOT_LLM_PROXY_BASE}/health", headers=hdrs, timeout=3.0)
            if r.ok:
                llm_detail = r.json()
                llm_ok = llm_detail.get("status") == "ok"
        except Exception as exc:
            llm_detail = {"error": str(exc)}
    return {
        "ok": asr_ok and tts_ok and llm_ok,
        "status": "ready" if (asr_ok and tts_ok and llm_ok) else "degraded",
        "backend": "agibot_x2",
        "model": "SenseVoiceSmall + Paraformer-Stream + CosyVoice-300M-SFT + AgiBot-LLM-Proxy(vLLM-Qwen2.5-14B)",
        "asr": asr_ok,
        "sensevoice": asr_ok,
        "paraformer_stream": asr_ok,
        "tts": tts_ok,
        "cosyvoice": tts_ok,
        "llm_proxy": llm_ok,
        "asr_detail": asr_detail,
        "tts_detail": tts_detail,
        "llm_detail": llm_detail,
    }


@app.get("/v1/models")
def models():
    return {
        "object": "list",
        "data": [
            {"id": "agibot-sensevoice-small", "object": "model"},
            {"id": "agibot-paraformer-stream", "object": "model"},
            {"id": "agibot-cosyvoice-300m-sft", "object": "model"},
        ],
    }


@app.post("/asr/sensevoice")
async def asr_sensevoice(request: Request):
    t0 = time.time()
    body = await request.body()
    if not body:
        raise HTTPException(status_code=400, detail="Empty audio")
    pcm = _wav_or_pcm_to_pcm16k(body)
    hdrs = _auth_headers()
    hdrs["Content-Type"] = "application/octet-stream"
    try:
        with _session() as s:
            r = s.post(f"{AGIBOT_ASR_BASE}/asr", data=pcm, headers=hdrs, timeout=30.0)
        if not r.ok:
            raise HTTPException(status_code=502, detail=f"AgiBot ASR error {r.status_code}: {r.text[:200]}")
        data = r.json()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"AgiBot ASR unreachable: {exc}")
    raw_txt = str(data.get("text") or "")
    clean = _clean_text(raw_txt)
    return {
        "text": clean,
        "raw_text": raw_txt,
        "model": "SenseVoiceSmall",
        "latency_ms": int((time.time() - t0) * 1000),
    }


@app.post("/asr/paraformer/stream")
async def asr_paraformer_stream(request: Request):
    event_id = request.headers.get("X-Event-Id")
    is_end = request.headers.get("X-Is-End", "false").lower() == "true"
    if not event_id:
        raise HTTPException(status_code=400, detail="Missing X-Event-Id header")
    body = await request.body()
    pcm = _wav_or_pcm_to_pcm16k(body) if body else b""
    hdrs = _auth_headers()
    hdrs["X-Event-Id"] = event_id
    hdrs["X-Is-End"] = "true" if is_end else "false"
    hdrs["Content-Type"] = "application/octet-stream"
    try:
        with _session() as s:
            r = s.post(f"{AGIBOT_ASR_BASE}/asr/stream", data=pcm, headers=hdrs, timeout=30.0)
        if not r.ok:
            raise HTTPException(status_code=502, detail=f"AgiBot Paraformer stream error {r.status_code}: {r.text[:200]}")
        data = r.json()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"AgiBot Paraformer stream unreachable: {exc}")
    if is_end and "text" in data:
        data["raw_text"] = data["text"]
        data["text"] = _clean_text(str(data["text"]))
    data["model"] = "Paraformer-Stream"
    return data


@app.post("/v1/chat/completions")
async def openai_audio_compat(request: Request):
    """OpenAI audio-input compatibility endpoint backed by AgiBot SenseVoiceSmall."""
    payload = await request.json()
    b64_audio: Optional[str] = None
    for msg in payload.get("messages", []):
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "input_audio":
                    b64_audio = (part.get("input_audio") or {}).get("data")
                    break
    if not b64_audio:
        raise HTTPException(status_code=400, detail="Missing input_audio.data")
    raw_audio = base64.b64decode(b64_audio)
    pcm = _wav_or_pcm_to_pcm16k(raw_audio)
    hdrs = _auth_headers()
    hdrs["Content-Type"] = "application/octet-stream"
    with _session() as s:
        r = s.post(f"{AGIBOT_ASR_BASE}/asr", data=pcm, headers=hdrs, timeout=30.0)
    if not r.ok:
        raise HTTPException(status_code=502, detail=f"AgiBot ASR error {r.status_code}")
    clean = _clean_text(str(r.json().get("text") or ""))
    return {
        "id": f"agibot-asr-{int(time.time() * 1000)}",
        "object": "chat.completion",
        "model": "agibot-sensevoice-small",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": clean}, "finish_reason": "stop"}],
    }


def _call_cosyvoice_wav(text: str, speaker: str, speed: float) -> bytes:
    hdrs = _auth_headers()
    with _session() as s:
        r = s.post(
            f"{AGIBOT_TTS_BASE}/tts/pcm_stream",
            json={"text": text, "mode": "sft_preset", "speaker": speaker, "speed": speed},
            headers=hdrs,
            timeout=(5.0, 60.0),
        )
    if not r.ok:
        raise HTTPException(status_code=502, detail=f"AgiBot CosyVoice error {r.status_code}: {r.text[:200]}")
    raw_pcm = r.content
    sr = int(r.headers.get("X-Sample-Rate") or "16000")
    if len(raw_pcm) < 64 or (len(raw_pcm) % 2) != 0:
        raise HTTPException(status_code=502, detail=f"AgiBot CosyVoice returned invalid PCM len={len(raw_pcm)}")
    proc_pcm = b"".join(_stream_pcm_through_ffmpeg([raw_pcm], sample_rate=sr))
    if len(proc_pcm) < 64:
        proc_pcm = raw_pcm
    return _pcm_to_wav_bytes(proc_pcm, sample_rate=sr)


@app.post("/tts/cosyvoice")
async def tts_cosyvoice(request: Request):
    data = await request.json()
    text = str(data.get("text") or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="text is required")
    speaker = str(data.get("speaker") or DEFAULT_SPEAKER)
    speed = float(data.get("speed") or DEFAULT_SPEED)
    wav_bytes = _call_cosyvoice_wav(text, speaker, speed)
    return Response(content=wav_bytes, media_type="audio/wav")


@app.post("/llm/chat/completions")
async def llm_proxy_chat(request: Request):
    """Forward chat/completions through AgiBot llm_proxy.py (:18092) -> vLLM (:8011)."""
    payload = await request.json()
    payload["model"] = "Qwen/Qwen2.5-14B-Instruct"
    payload.pop("chat_template_kwargs", None)
    if "max_tokens" in payload:
        payload["max_tokens"] = min(int(payload["max_tokens"]), 256)
    hdrs = _auth_headers()
    hdrs["Content-Type"] = "application/json"
    try:
        with _session() as s:
            r = s.post(
                f"{AGIBOT_LLM_PROXY_BASE}/v1/chat/completions",
                json=payload,
                headers=hdrs,
                timeout=(5.0, 60.0),
            )
        if not r.ok:
            raise HTTPException(status_code=502, detail=f"AgiBot LLM proxy error {r.status_code}: {r.text[:300]}")
        return r.json()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"AgiBot LLM proxy unreachable: {exc}")


@app.post("/tts/cosyvoice/stream")
async def tts_cosyvoice_stream(request: Request):
    """True zero-buffer PCM streaming passthrough from AgiBot CosyVoice-300M-SFT (:18093)."""
    data = await request.json()
    text = str(data.get("text") or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="text is required")
    speaker = str(data.get("speaker") or DEFAULT_SPEAKER)
    speed = float(data.get("speed") or DEFAULT_SPEED)
    hdrs = _auth_headers()
    s = _session()
    try:
        r = s.post(
            f"{AGIBOT_TTS_BASE}/tts/pcm_stream",
            json={"text": text, "mode": "sft_preset", "speaker": speaker, "speed": speed},
            headers=hdrs,
            stream=True,
            timeout=(5.0, 60.0),
        )
    except Exception as exc:
        s.close()
        raise HTTPException(status_code=502, detail=f"AgiBot CosyVoice stream unreachable: {exc}")
    if not r.ok:
        msg = r.text[:200]
        r.close()
        s.close()
        raise HTTPException(status_code=502, detail=f"AgiBot CosyVoice stream error {r.status_code}: {msg}")
    sr = r.headers.get("X-Sample-Rate") or "16000"

    def _raw_iter():
        try:
            for chunk in r.iter_content(chunk_size=4096):
                if chunk:
                    yield chunk
        finally:
            try:
                r.close()
            except Exception:
                pass
            try:
                s.close()
            except Exception:
                pass

    def _gen():
        for out_ck in _stream_pcm_through_ffmpeg(_raw_iter(), sample_rate=int(sr)):
            if out_ck:
                yield out_ck

    return StreamingResponse(
        _gen(),
        media_type="audio/pcm",
        headers={
            "X-Sample-Rate": sr,
            "X-Channel-Count": "1",
            "X-Sample-Format": "S16LE",
        },
    )


@app.post("/synthesize")
async def tts_synthesize_compat(request: Request):
    """Backward-compatible /synthesize endpoint backed by AgiBot CosyVoice-300M-SFT."""
    return await tts_cosyvoice(request)


# ============================================================
# Remote USB Microphone Capture on 192.168.31.37 (ALSA -> HTTP PCM Stream)
# ============================================================
def _list_alsa_capture_devices():
    """Parse `arecord -l` into structured capture devices (auto-detects USB wireless mics)."""
    try:
        out = subprocess.check_output(["arecord", "-l"], stderr=subprocess.STDOUT, timeout=3.0).decode("utf-8", errors="ignore")
    except Exception:
        return []
    devs = []
    pat = re.compile(r"card\s+(\d+):\s*([^\[]+)\[([^\]]+)\],\s*device\s+(\d+):\s*([^\[]+)\[([^\]]+)\]")
    for line in out.splitlines():
        m = pat.search(line)
        if not m:
            continue
        card, card_id, card_name, dev, dev_id, dev_name = m.groups()
        alsa_id = f"plughw:{card},{dev}"
        label = f"{card_name.strip()} ({dev_name.strip()})"
        is_usb = ("usb" in line.lower()) or ("maono" in line.lower()) or ("mic" in line.lower())
        devs.append({
            "device": alsa_id,
            "card": int(card),
            "subdev": int(dev),
            "label": label,
            "is_usb": is_usb,
        })
    devs.sort(key=lambda d: (0 if "maono" in d["label"].lower() else (1 if d["is_usb"] else 2), d["card"], d["subdev"]))
    return devs


@app.get("/mic/devices")
async def mic_devices():
    devs = _list_alsa_capture_devices()
    default_dev = devs[0]["device"] if devs else None
    return {"ok": True, "default": default_dev, "devices": devs}


@app.get("/mic/pcm_stream")
async def mic_pcm_stream(device: str = "auto", rate: int = 16000):
    devs = _list_alsa_capture_devices()
    target = device.strip() if device else "auto"
    if not target or target == "auto":
        if not devs:
            raise HTTPException(status_code=404, detail="No ALSA capture microphone found on 37")
        target = devs[0]["device"]
    if not re.match(r"^(plug)?hw:\d+,\d+$", target):
        raise HTTPException(status_code=400, detail=f"Invalid ALSA device: {target}")

    proc = subprocess.Popen(
        ["arecord", "-D", target, "-f", "S16_LE", "-r", str(rate), "-c", "1", "-t", "raw", "-q"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        bufsize=0,
    )

    def _gen():
        assert proc.stdout is not None
        try:
            while True:
                # 16000 Hz * 2 bytes * 0.064s = 2048 bytes (~64ms chunks, low latency)
                ck = proc.stdout.read(2048)
                if not ck:
                    break
                yield ck
        finally:
            try:
                proc.terminate()
                proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    return StreamingResponse(
        _gen(),
        media_type="audio/pcm",
        headers={
            "X-Sample-Rate": str(rate),
            "X-Channel-Count": "1",
            "X-Sample-Format": "S16LE",
            "X-Mic-Device": target,
        },
    )
