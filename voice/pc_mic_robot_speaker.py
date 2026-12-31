#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
小盖实时语音交互控制台（电脑端 / 37 远端无线麦实时 VAD 输入 -> 192.168.31.37 推理 -> 机器人 192.168.31.167 扬声器输出）

特性：
- 实时对话模式：浏览器持续采集本机 Windows 电脑麦克风，内置实时音量条、麦克风设备切换与自动 VAD 断句，免每次按键
- 自动增益归一化：自动校正低音量麦克风输入并确保严格 16 kHz / mono / 16-bit PCM WAV，避免 MiniCPM-o 判空或 422
- 语音输出：通过 SSH 流式推送到机器人 192.168.31.167 的 PulseAudio 扬声器 (paplay) 播放
- 真实播报完成回执：仅当机器人扬声器完整播完且未被中途打断时，才登记 confirmation.presented
- 可选对接 HALO Mock (http://127.0.0.1:8765)
"""

from __future__ import annotations

import asyncio
import audioop
import base64
import io
import json
import os
import queue
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
import wave
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
import uvicorn

from xiaogai_reception_adapter import _http_post_json
from gift_courier_voice import (
    F41_DEPART,
    F42_GRASPED,
    F46_SINGLE_END,
    GIFT_COURIER_SYSTEM_PROMPT,
    GiftCourierStateMachine,
    P00_GREETING,
    TURN_SCHEMA,
    expand_order_items,
    fast_parse_order_turn,
    format_f43_ready_handover,
    format_multi_depart,
    format_multi_grasped,
    is_explicit_confirmation,
)

from agibot_voice_adapter import AgiBotASRClient, AgiBotTTSClient

ROBOT_HOST = os.getenv("XIAOGAI_ROBOT_HOST", "galbot@192.168.31.167")
ROBOT_IP = ROBOT_HOST.split("@")[-1]
ROBOT_BRIDGE_URL = os.getenv("XIAOGAI_ROBOT_BRIDGE_URL", f"http://{ROBOT_IP}:8799").rstrip("/")
ROBOT_SINK = os.getenv(
    "XIAOGAI_ROBOT_SINK",
    "alsa_output.usb-Burr-Brown_from_TI_USB_Audio_DAC-00.analog-stereo",
)
VOICE_BACKEND = os.getenv("XIAOGAI_VOICE_BACKEND", "agibot").strip().lower()
GPU_IP = os.getenv("G1_GPU_IP", "192.168.31.37").strip()
GPU_HOST = os.getenv("G1_GPU_HOST", f"root@{GPU_IP}").strip()
QWEN_BASE = os.getenv("XIAOGAI_QWEN_URL", f"http://{GPU_IP}:8011").rstrip("/")
ASR_BASE = os.getenv("XIAOGAI_ASR_URL", f"http://{GPU_IP}:8013").rstrip("/")
ASR_FALLBACK_BASE = os.getenv("XIAOGAI_ASR_FALLBACK_URL", "http://127.0.0.1:8013").rstrip("/")
TTS_BASE = os.getenv("XIAOGAI_TTS_URL", f"http://{GPU_IP}:8013").rstrip("/")
HALO_BASE = os.getenv("XIAOGAI_HALO_URL", "http://127.0.0.1:8765").rstrip("/")
_AGIBOT_ASR = AgiBotASRClient(ASR_BASE)
_AGIBOT_TTS = AgiBotTTSClient(TTS_BASE)


def normalize_wav_16k(wav_bytes: bytes) -> Tuple[bytes, float, int]:
    """转为严格 16kHz mono 16-bit PCM WAV，并在音量过低时自动增益，返回 (wav_bytes, sec, peak)。"""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
        w, ch, rate = wf.getsampwidth(), wf.getnchannels(), wf.getframerate()
    if ch == 2:
        raw = audioop.tomono(raw, w, 0.5, 0.5)
    if w != 2:
        raw = audioop.lin2lin(raw, w, 2)
    if rate != 16000:
        raw, _ = audioop.ratecv(raw, 2, 1, rate, 16000, None)
    # 截断超过 28 秒的录音，满足 mini_service 480000 帧上限
    max_bytes = 28 * 16000 * 2
    if len(raw) > max_bytes:
        raw = raw[:max_bytes]
    sec = round(len(raw) / 32000.0, 2)
    peak = audioop.max(raw, 2) if raw else 0
    # 若有声但音量偏小，自动增益到目标峰值 ~16000（避免 MiniCPM-o <0.001 静音过滤）
    if 80 <= peak < 10000:
        gain = min(12.0, 16000.0 / float(peak))
        raw = audioop.mul(raw, 2, gain)
        peak = audioop.max(raw, 2)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(raw)
    return buf.getvalue(), sec, peak


def pick_semantic_action(action: str, reply: str, user_text: str) -> str:
    """根据本轮回答语义从 45 条机器人动作库中挑选匹配的上半身动作（腿部高度已锁定）。"""
    txt = f"{user_text} {reply}"
    if any(k in txt for k in ("再见", "拜拜", "慢走", "下次再来")):
        return "goodbye"
    if any(k in txt for k in ("谢谢", "感谢")):
        return "bow"
    if any(k in txt for k in ("你好", "欢迎", "我是小盖", "打招呼")):
        return "double_greet"
    if action == "confirm" or any(k in txt for k in ("好耶", "确认", "提交")):
        return "joyful_cheer"
    if action == "update":
        return "slight_agreement"
    if action == "discard":
        return "slight_deny"
    if action == "clarify" or any(k in txt for k in ("不好意思", "不太行", "不会", "没有", "抱歉")):
        return "shrug_shake"
    if any(k in txt for k in ("蓝色小牛", "黄色小鸡", "红色小老虎", "玩偶")):
        return "beckon"
    return "gentle_shake"


def apply_noise_gate_16k(wav_16k: bytes, min_rms: float = 0.20) -> Tuple[bytes, float]:
    """对 16kHz mono PCM16 WAV 计算 30ms 帧最大 RMS，并对低于门限的静音/底噪帧做平滑降噪衰减。"""
    try:
        with wave.open(io.BytesIO(wav_16k), "rb") as wf:
            raw = wf.readframes(wf.getnframes())
            ch, sw, rate = wf.getnchannels(), wf.getsampwidth(), wf.getframerate()
        if sw != 2 or not raw:
            return wav_16k, 0.0
        frame_bytes = max(2, int(rate * 0.030) * sw * ch)  # 30ms 帧
        n_frames = (len(raw) + frame_bytes - 1) // frame_bytes
        frame_rms = []
        for i in range(n_frames):
            chunk = raw[i * frame_bytes : (i + 1) * frame_bytes]
            if len(chunk) >= 2:
                r = audioop.rms(chunk, 2) / 32768.0
            else:
                r = 0.0
            frame_rms.append(r)
        max_rms = max(frame_rms) if frame_rms else 0.0
        if max_rms < min_rms:
            return wav_16k, max_rms
        # 帧级降噪门限：低于 0.35 * min_rms 且前后无有效语音的底噪帧衰减至 0.06 倍（-24dB）
        gate_floor = max(0.01, min_rms * 0.35)
        keep = [r >= gate_floor for r in frame_rms]
        # 前后各保留 2 帧（60ms）过渡，绝不切掉辅音开头和尾音
        keep_pad = [any(keep[max(0, i - 2) : min(n_frames, i + 3)]) for i in range(n_frames)]
        out_raw = bytearray()
        for i in range(n_frames):
            chunk = raw[i * frame_bytes : (i + 1) * frame_bytes]
            if keep_pad[i] or len(chunk) < 2:
                out_raw.extend(chunk)
            else:
                out_raw.extend(audioop.mul(chunk, 2, 0.06))
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(ch)
            wf.setsampwidth(sw)
            wf.setframerate(rate)
            wf.writeframes(bytes(out_raw))
        return buf.getvalue(), max_rms
    except Exception:
        return wav_16k, 1.0


def normalize_tts_wav_loudness(wav_bytes: bytes, gain_scale: float = 1.0) -> bytes:
    """将 Qwen3-TTS 输出音频响度归一化到与机器人内置迎宾播报一致的峰值 (~28000/32768)。"""
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            raw = wf.readframes(wf.getnframes())
            w, ch, rate = wf.getsampwidth(), wf.getnchannels(), wf.getframerate()
        if w != 2 or not raw:
            return wav_bytes
        peak = audioop.max(raw, 2)
        if peak > 0:
            target_peak = min(31500.0, 28000.0 * max(0.3, min(2.0, float(gain_scale))))
            factor = target_peak / float(peak)
            # 防止极端放大爆音
            factor = max(0.25, min(3.5, factor))
            raw = audioop.mul(raw, 2, factor)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(ch)
            wf.setsampwidth(2)
            wf.setframerate(rate)
            wf.writeframes(raw)
        return buf.getvalue()
    except Exception:
        return wav_bytes


def notify_robot_bridge(path: str, payload: Optional[dict] = None) -> None:
    """通知机器人端 galbot_reception 切换 SPEAKING/触发语义动作或停止原厂迎宾播报。"""
    try:
        _http_post_json(f"{ROBOT_BRIDGE_URL}{path}", payload or {}, timeout=1.5)
    except Exception:
        pass


class RobotSpeakerController:
    """在机器人 192.168.31.167 扬声器上播放 WAV，并支持随时打断与真实播完回执。"""

    def __init__(self, robot_host: str = ROBOT_HOST, sink: str = ROBOT_SINK):
        self.robot_host = robot_host
        self.sink = sink
        self.volume_scale = 1.0
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._speaking = False

    def is_speaking(self) -> bool:
        with self._lock:
            return self._speaking

    def stop(self, *, force_remote: bool = False) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
            self._speaking = False
        was_running = proc is not None and proc.poll() is None
        if was_running:
            try:
                proc.kill()
            except Exception:
                pass
        if not (was_running or force_remote):
            return
        try:
            subprocess.run(
                [
                    "ssh",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "ConnectTimeout=3",
                    self.robot_host,
                    "pkill -9 paplay 2>/dev/null || true",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=4,
            )
        except Exception:
            pass

    def play_wav_blocking(self, wav_bytes: bytes) -> bool:
        # 仅在当前确有播报进程存活时才发远程 stop，避免每次播报多出一次 0.5s SSH 往返延迟
        with self._lock:
            has_active = self._proc is not None and self._proc.poll() is None
        if has_active:
            self.stop()
        wav_bytes = normalize_tts_wav_loudness(wav_bytes, self.volume_scale)
        cmd = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=5",
            self.robot_host,
            f"pkill -9 paplay 2>/dev/null || true; paplay --latency-msec=80 --device={self.sink}",
        ]
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        with self._lock:
            self._proc = proc
            self._speaking = True
        try:
            _, stderr = proc.communicate(input=wav_bytes, timeout=60)
            rc = proc.returncode
            if rc == 0:
                time.sleep(0.35)  # 等待 USB DAC 尾音彻底播完，防止下一句提前截断尾音
        except subprocess.TimeoutExpired:
            proc.kill()
            return False
        except Exception:
            return False
        finally:
            with self._lock:
                still_mine = self._proc is proc
                if still_mine:
                    self._proc = None
                    self._speaking = False
        if rc != 0:
            err_msg = (stderr or b"").decode("utf-8", "ignore").strip()
            if err_msg:
                print(f"[RobotSpeaker] paplay rc={rc}: {err_msg}", flush=True)
            return False
        return still_mine

    def play_pcm_stream_blocking(
        self,
        pcm_iter,
        sample_rate: int = 16000,
        check_abort=None,
    ) -> Tuple[bool, bytes]:
        """真流式直写机器人 paplay：收到首块 PCM 立刻开声，边合成边播报，返回 (completed, full_pcm)。"""
        with self._lock:
            has_active = self._proc is not None and self._proc.poll() is None
        if has_active:
            self.stop()
        cmd = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=5",
            self.robot_host,
            f"pkill -9 paplay 2>/dev/null || true; paplay --latency-msec=80 --raw --rate={sample_rate} --format=s16le --channels=1 --device={self.sink}",
        ]
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        with self._lock:
            self._proc = proc
            self._speaking = True
        collected = bytearray()
        rem = b""
        aborted = False
        gain = max(0.3, min(1.8, float(self.volume_scale)))
        try:
            for chunk in pcm_iter:
                if check_abort and check_abort():
                    aborted = True
                    break
                if not chunk:
                    continue
                data = rem + chunk
                if len(data) % 2 == 1:
                    rem = data[-1:]
                    data = data[:-1]
                else:
                    rem = b""
                if not data:
                    continue
                collected.extend(data)
                out_pcm = audioop.mul(data, 2, gain) if abs(gain - 1.0) > 1e-3 else data
                try:
                    assert proc.stdin is not None
                    proc.stdin.write(out_pcm)
                    proc.stdin.flush()
                except Exception:
                    aborted = True
                    break
            if proc.stdin:
                try:
                    proc.stdin.close()
                except Exception:
                    pass
                proc.stdin = None
            if aborted:
                try:
                    proc.kill()
                except Exception:
                    pass
                return False, bytes(collected)
            stderr = proc.stderr.read() if proc.stderr else b""
            rc = proc.wait(timeout=60)
            if rc == 0:
                time.sleep(0.35)
        except Exception as exc:
            print(f"[RobotSpeaker] stream play exception: {exc}", flush=True)
            try:
                proc.kill()
            except Exception:
                pass
            return False, bytes(collected)
        finally:
            with self._lock:
                still_mine = self._proc is proc
                if still_mine:
                    self._proc = None
                    self._speaking = False
        if rc != 0:
            err_msg = (stderr or b"").decode("utf-8", "ignore").strip()
            if err_msg:
                print(f"[RobotSpeaker] stream paplay rc={rc}: {err_msg}", flush=True)
            return False, bytes(collected)
        return still_mine, bytes(collected)


class DeskVoiceSession:
    """单会话状态机（严格对齐 G1 礼物派送员 v1.0）：
    faster-whisper(8013)/MiniCPM-o(8012) -> Qwen4(8011) -> GiftCourierStateMachine -> HALO Mock(8765) -> Qwen3-TTS(18103) -> 机器人扬声器。
    """

    def __init__(self, speaker: RobotSpeakerController):
        self.speaker = speaker
        self._lock = threading.RLock()
        self._turn_lock = threading.Lock()
        self._speak_serial_lock = threading.Lock()
        self._gen = 0
        self.auto_exec_live = os.getenv("XIAOGAI_AUTO_EXEC_LIVE", "1") != "0"
        self.asr_engine = "sensevoice"  # "sensevoice"(37:8013 GPU 中文极速) 或 "whisper"(237:8013 备用)
        self._tts_pipeline_active = False
        self._speak_cooldown_until = 0.0
        self._last_spoken_text = ""
        self._tts_cache: Dict[str, bytes] = {}
        self._tts_cache_lock = threading.Lock()
        self.sm = GiftCourierStateMachine()
        self.history: List[Dict[str, Any]] = []

    def reset(self) -> Dict[str, Any]:
        self.speaker.stop()
        with self._lock:
            self._gen += 1
            self.sm.reset_all()
            self.history = []
            return self.state_dict()

    def interrupt(self) -> Dict[str, Any]:
        with self._lock:
            self._gen += 1
            self.sm.pending_confirm_prompt = None
            self.sm.presented_receipt = None
        self.speaker.stop()
        return self.state_dict()

    def is_echo_blocked(self) -> bool:
        with self._lock:
            return self._tts_pipeline_active or self.speaker.is_speaking() or (time.time() < self._speak_cooldown_until)

    def _is_likely_self_echo(self, asr_text: str) -> bool:
        """若识别文本与机器人正在播报或刚说的话高度重合，直接判定为机器人扬声器回声并丢弃（点单确认词与常见打招呼绝不误拦）。"""
        if self.sm.mode == self.sm.MODE_ORDERING and is_explicit_confirmation(asr_text):
            return False
        t = re.sub(r"[\s，,。！？!?、~～：:；;“”\"']", "", asr_text or "")
        if not t:
            return False
        # 顾客主动打招呼绝不当作自回声丢弃
        if t in ("你好", "你好呀", "你好小盖", "小盖你好", "哈喽", "哈喽小盖", "小盖", "嗨小盖", "嗨"):
            return False
        actively_speaking = self._tts_pipeline_active or self.speaker.is_speaking()
        if (not actively_speaking) and ((time.time() - self._speak_cooldown_until) > 6.5):
            return False
        refs = [self._last_spoken_text, self.sm.last_bot_utterance]
        for ref_raw in refs:
            last = re.sub(r"[\s，,。！？!?、~～：:；;“”\"']", "", ref_raw or "")
            if not last:
                continue
            if len(t) >= 4 and (t in last):
                return True
            if len(t) >= 6:
                bigrams = [t[i : i + 2] for i in range(len(t) - 1)]
                hit = sum(1 for bg in bigrams if bg in last)
                if bigrams and (hit / len(bigrams)) >= 0.65:
                    return True
        return False

    def state_dict(self) -> Dict[str, Any]:
        with self._lock:
            # 仅反映真实播报状态，不叠加冗长冷却期，确保机器人问完“对吧？”后立刻解锁收音
            is_spk = self._tts_pipeline_active or self.speaker.is_speaking()
            return {
                "mode": self.sm.mode,
                "session_id": self.sm.session_id,
                "draft_id": self.sm.draft_id,
                "revision": self.sm.revision,
                "turn_id": self.sm.turn_id,
                "items": deepcopy(self.sm.items),
                "pending_qty": self.sm.pending_qty,
                "right_arm_frozen": self.sm.right_arm_frozen,
                "confirmation_ready": self.sm.presented_receipt is not None,
                "locked_order_id": self.sm.locked_order_id,
                "locked_submission_id": self.sm.locked_submission_id,
                "auto_exec_live": self.auto_exec_live,
                "asr_engine": self.asr_engine,
                "speaking": is_spk,
                "history": deepcopy(self.history[-30:]),
            }

    def _asr_minicpm(self, wav_16k: bytes, engine: Optional[str] = None) -> str:
        eng = (engine or self.asr_engine or "sensevoice").lower()
        return _AGIBOT_ASR.transcribe(wav_16k, engine=eng)

    def _interpret_qwen4(self, messages: List[Dict[str, str]]) -> dict:
        payload = {
            "model": "Qwen/Qwen2.5-14B-Instruct",
            "temperature": 0,
            "max_tokens": 256,
            "messages": messages,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "gift_courier_turn", "strict": True, "schema": TURN_SCHEMA},
            },
        }
        # 统一经由智元 llm_proxy.py (:18092) -> vLLM Qwen2.5-14B (:8011)
        res = _http_post_json(f"{ASR_BASE}/llm/chat/completions", payload, timeout=60.0)
        choice = res["choices"][0]
        if choice.get("finish_reason") not in ("stop", "length", None):
            raise ValueError(f"LLM 未完整生成: {choice.get('finish_reason')}")
        return json.loads(choice["message"]["content"])

    def _prewarm_tts_lines(self, texts: List[str]) -> None:
        """后台并发预合成固定阶段话术并缓存 WAV，使抓取/交付各节点触发时 0ms 零延迟开声。"""
        uniq = [t.strip() for t in texts if t and t.strip()]
        def _one(t: str):
            with self._tts_cache_lock:
                if t in self._tts_cache:
                    return
            try:
                wav = self._tts_qwen3(t)
                if wav:
                    with self._tts_cache_lock:
                        self._tts_cache[t] = wav
            except Exception as exc:
                print(f"[TTS_PREWARM] warn: {exc}", flush=True)
        for t in uniq:
            threading.Thread(target=_one, args=(t,), daemon=True).start()

    def _tts_qwen3(self, text: str) -> bytes:
        with self._tts_cache_lock:
            cached = self._tts_cache.get(text)
        if cached:
            return cached
        # 统一使用智元封装的 CosyVoice-300M-SFT（固定 SFT 音色、纯本地零公网依赖）
        return _AGIBOT_TTS.synthesize_wav(text)

    def _halo_post(self, path: str, body: dict) -> Optional[dict]:
        if not HALO_BASE:
            return None
        try:
            return _http_post_json(f"{HALO_BASE}{path}", body, timeout=0.8)
        except Exception:
            return None

    def _sync_showcase(self, body: dict) -> None:
        """异步同步实时对话与机器人执行阶段到 Showcase 展示屏 (:8765)。"""
        if not HALO_BASE:
            return
        threading.Thread(
            target=self._halo_post,
            args=("/api/v1/live/sync", body),
            daemon=True,
        ).start()

    def speak_oneway_blocking(self, text: str, *, robot_action: str = "", tag_label: str = "F") -> bool:
        """单向功能播报（F41–F46 / F51–F58 / P00），等待扬声器实际播完后返回 True。"""
        if not text:
            return True
        with self._lock:
            self.history.append(
                {
                    "turn_id": self.sm.turn_id,
                    "source": "system",
                    "user": f"[{tag_label}]",
                    "action": tag_label,
                    "robot_action": robot_action,
                    "reply": text,
                    "items": deepcopy(self.sm.items),
                    "prompt_id": None,
                    "llm_sec": 0.0,
                    "tts_sec": 0.0,
                    "playback": "playing",
                }
            )
            hist_idx = len(self.history) - 1
        t0 = time.time()
        wav = self._tts_qwen3(text)
        t_tts = round(time.time() - t0, 2)
        with self._lock:
            if 0 <= hist_idx < len(self.history):
                self.history[hist_idx]["tts_sec"] = t_tts
        with self._speak_serial_lock:
            tid = f"SYS-{int(time.time() * 1000) % 1000000}"
            self._sync_showcase({"kind": "chat", "role": "assistant", "text": text, "status": "SPEAKING", "turn_id": tid})
            with self._lock:
                self._tts_pipeline_active = True
                self._last_spoken_text = text
            try:
                notify_robot_bridge("/speaking/start", {"action": robot_action})
                ok = self.speaker.play_wav_blocking(wav)
                notify_robot_bridge("/speaking/stop", {})
            finally:
                with self._lock:
                    self._tts_pipeline_active = False
                    self._speak_cooldown_until = time.time() + 0.55
                self._sync_showcase({"kind": "chat", "role": "assistant", "text": text, "status": "COMPLETED", "turn_id": tid})
        with self._lock:
            if 0 <= hist_idx < len(self.history):
                self.history[hist_idx]["playback"] = "done" if ok else "interrupted"
        return ok

    def trigger_p00(self) -> Dict[str, Any]:
        with self._lock:
            self.sm.greeted_this_session = False
            msg = self.sm.trigger_p00_greeting()
        if not msg:
            return {"ok": False, "error": f"当前模式 {self.sm.mode} 不允许迎宾", "state": self.state_dict()}
        threading.Thread(
            target=self.speak_oneway_blocking,
            args=(msg,),
            kwargs={"robot_action": "double_greet", "tag_label": "P00迎宾"},
            daemon=True,
        ).start()
        return {"ok": True, "reply": msg, "state": self.state_dict()}

    def run_simulated_delivery_voice(self, *, placements: Optional[List[Dict[str, str]]] = None) -> Dict[str, Any]:
        """联调模式：按 v1.0 完整单向播报单件 F41->F42->F43->F46 或多件 F51..F58，并在结束语实际播完后立刻回 FREE。"""
        with self._lock:
            if self.sm.mode not in (self.sm.MODE_EXECUTING, self.sm.MODE_ENDING_PLAYBACK):
                # 若当前未锁单，用默认单件蓝色小牛做演示
                if not self.sm.locked_items:
                    self.sm.items = [{"toy_tag": "蓝色小牛", "quantity": 1}]
                    self.sm.on_order_locked("demo-voice-order")
            flat = expand_order_items(self.sm.locked_items or self.sm.items)

        def _worker():
            if len(flat) == 1:
                self.speak_oneway_blocking(F41_DEPART, robot_action="gentle_shake", tag_label="F41出发")
                time.sleep(0.4)
                self.speak_oneway_blocking(F42_GRASPED, robot_action="joyful_cheer", tag_label="F42抓到")
                time.sleep(0.4)
                self.speak_oneway_blocking(format_f43_ready_handover(flat[0]), robot_action="beckon", tag_label="F43递交")
                time.sleep(0.4)
                pid, end_text = self.sm.begin_ending_playback()
                try:
                    self.speak_oneway_blocking(end_text, robot_action="bow", tag_label="F46结束语")
                finally:
                    with self._lock:
                        if not self.sm.on_ending_played(pid):
                            self.sm.reset_all()
            else:
                for idx in range(len(flat)):
                    if idx == 0 or idx == len(flat) - 1 or len(flat) == 2:
                        self.speak_oneway_blocking(format_multi_depart(flat, idx), tag_label="F51/F53出发")
                        time.sleep(0.3)
                    g_msg = format_multi_grasped(flat, idx)
                    if g_msg:
                        self.speak_oneway_blocking(g_msg, tag_label="F52/F54抓到")
                        time.sleep(0.3)
                pid, end_text = self.sm.begin_ending_playback(placements=placements)
                ok = self.speak_oneway_blocking(end_text, robot_action="bow", tag_label="F55-58结束语")
                if ok:
                    with self._lock:
                        self.sm.on_ending_played(pid)

        threading.Thread(target=_worker, daemon=True).start()
        return {"ok": True, "message": "已启动 v1.0 动作播报与结束语回自由态联调", "state": self.state_dict()}

    def _ensure_sam3_ready(self) -> None:
        """极速确保 GPU 37 (:8001) SAM 3 就绪：先 0.8s HTTP 探活，仅异常时才走 SSH 拉起。"""
        try:
            with urllib.request.urlopen(f"http://{GPU_IP}:8001/health", timeout=0.8) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        try:
            subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6", GPU_HOST, "/home/user/sam3-deploy/ensure_sam3_server.sh"],
                timeout=25.0,
                check=False,
            )
        except Exception as exc:
            print(f"[SAM3_PRECHECK] warn: {exc}", flush=True)

    def _run_live_single_order_with_voice(self, doll_tag: str) -> None:
        """单只玩偶锁单后：自动执行一键全流程（手递交付）并按精确动作节点 0ms 零延迟播报 F41 -> F42 -> F43 -> F46 -> 回 FREE。"""
        tag_to_key = {"蓝色小牛": "cow", "黄色小鸡": "chick", "红色小老虎": "tiger"}
        doll_key = tag_to_key.get(doll_tag, "cow")
        # 0. 并行预合成全部阶段语音 WAV + 后台探活 SAM3（完全不阻塞真机链路启动！）
        f43_text = format_f43_ready_handover(doll_tag)
        f44_retract_text = "哈哈哈，您收回手我也可以伸出去给您哟！"
        f45_reach_text = "哈哈哈，来我手里拿呀！"
        self._prewarm_tts_lines([F41_DEPART, F42_GRASPED, f43_text, f44_retract_text, f45_reach_text])
        threading.Thread(target=self._ensure_sam3_ready, daemon=True).start()
        # 1. 异步同步展示屏，并将停止迎宾与启动真机合并进单次 SSH（省去额外 SSH 握手与 0.6s 等待）
        self._sync_showcase({"kind": "start", "dolls": [doll_key], "delivery_mode": "hand", "request_text": f"一只{doll_tag}（左臂视觉手递）"})
        motion.mark_stopped_local()
        # 2. 启动单进程极速抓取交付脚本并监听各精确物理节点触发 F41/F42/F43/F44/F45/F46
        cmd = [
            "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", ROBOT_HOST,
            f"set -o pipefail; pkill -f '[g]1_upper_body_reception' 2>/dev/null || true; "
            f"pkill -f '[g]albot_reception' 2>/dev/null || true; sleep 0.15; "
            f"GALBOT_CONFIG_DIR=/userdata/config/pw1 LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu:/data/galbot/lib "
            f"PYTHONPATH=/data/galbot/lib python3 -u /home/galbot/g1_tools/g1_fast_doll_pipeline.py "
            f"--doll {doll_key} --delivery-mode hand --max-retries 3 "
            f"2>&1 | grep -v --line-buffered NvMMLiteBlockCreate",
        ]
        f41_done = f42_done = f43_done = f46_done = False
        last_playful_ts = 0.0
        f46_thread: Optional[threading.Thread] = None
        f46_pid: Optional[str] = None
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="ignore")
        assert proc.stdout is not None
        for line in proc.stdout:
            print("[LIVE_PIPE_1]", line.rstrip(), flush=True)
            if "[Step 2/7]" in line:
                self._sync_showcase({"kind": "stage", "stage": "RESTORE", "doll": doll_key, "item_index": 1, "completed": 0})
            if (not f41_done) and ("Step 3/7" in line or "B → A" in line or "ITEM 1/1 START" in line):
                f41_done = True
                self._sync_showcase({"kind": "stage", "stage": "MOVE_B_TO_A", "doll": doll_key, "item_index": 1, "completed": 0})
                threading.Thread(target=self.speak_oneway_blocking, args=(F41_DEPART,), kwargs={"tag_label": "F41出发"}, daemon=True).start()
            elif "[Step 4/7]" in line:
                self._sync_showcase({"kind": "stage", "stage": "GRASP", "doll": doll_key, "item_index": 1, "completed": 0})
            elif "轮重试" in line:
                m_ret = re.search(r"准备第\s*(\d+)/(\d+)\s*轮重试", line)
                nxt_att = int(m_ret.group(1)) if m_ret else 2
                self._sync_showcase({"kind": "stage", "stage": "GRASP_RETRY", "doll": doll_key, "attempt": nxt_att, "item_index": 1, "completed": 0})
            elif (not f42_done) and ("三路判别确认已夹住" in line or "GRASPED]" in line or "Step 5/7" in line):
                # 在夹爪确认夹住玩偶的瞬间立刻播报 F42（不等 4-5s 撤回完成！）
                f42_done = True
                self._sync_showcase({"kind": "stage", "stage": "MOVE_A_TO_B", "doll": doll_key, "item_index": 1, "completed": 0})
                threading.Thread(target=self.speak_oneway_blocking, args=(F42_GRASPED,), kwargs={"tag_label": "F42抓到"}, daemon=True).start()
            elif (not f43_done) and ("Auto-taring wrist sensor" in line or "TensorRT Pose tracking" in line):
                # 在左臂真正伸到交付基准位、开始去皮/等待顾客接取的精确时刻播报 F43！
                f43_done = True
                self._sync_showcase({"kind": "stage", "stage": "HANDOVER", "doll": doll_key, "item_index": 1, "completed": 0})
                threading.Thread(target=self.speak_oneway_blocking, args=(f43_text,), kwargs={"tag_label": "F43递交"}, daemon=True).start()
            elif (not f46_done) and ("[HANDOVER_GESTURE] CUSTOMER_RETRACT" in line):
                now_p = time.time()
                if (now_p - last_playful_ts >= 5.0) and (not self._tts_pipeline_active):
                    last_playful_ts = now_p
                    threading.Thread(target=self.speak_oneway_blocking, args=(f44_retract_text,), kwargs={"tag_label": "F44前伸互动"}, daemon=True).start()
            elif (not f46_done) and ("[HANDOVER_GESTURE] CUSTOMER_REACH" in line):
                now_p = time.time()
                if (now_p - last_playful_ts >= 5.0) and (not self._tts_pipeline_active):
                    last_playful_ts = now_p
                    threading.Thread(target=self.speak_oneway_blocking, args=(f45_reach_text,), kwargs={"tag_label": "F45回收互动"}, daemon=True).start()
            elif (not f46_done) and ("交付触发 #" in line or "DELIVERED_HAND]" in line):
                # 顾客刚接走玩偶、松爪触发的瞬间立刻播报结束语（不等手臂完全收回与进程退出！）
                f46_done = True
                self._sync_showcase({"kind": "stage", "stage": "COMPLETE", "doll": doll_key, "item_index": 1, "completed": 1})
                f46_pid, end_text = self.sm.begin_ending_playback()
                f46_thread = threading.Thread(target=self.speak_oneway_blocking, args=(end_text,), kwargs={"tag_label": "F46结束语"}, daemon=True)
                f46_thread.start()
        rc = proc.wait()
        if rc == 0:
            try:
                if not f46_done:
                    self._sync_showcase({"kind": "stage", "stage": "COMPLETE", "doll": doll_key, "item_index": 1, "completed": 1})
                    f46_pid, end_text = self.sm.begin_ending_playback()
                    self.speak_oneway_blocking(end_text, tag_label="F46结束语")
                else:
                    if f46_thread is not None:
                        f46_thread.join(timeout=15.0)
            finally:
                with self._lock:
                    if not (f46_pid and self.sm.on_ending_played(f46_pid)):
                        self.sm.reset_all()
            motion.start_async()
        else:
            self._sync_showcase({"kind": "stage", "stage": "FAILED", "doll": doll_key, "item_index": 1, "completed": 0})
            print(f"[LIVE_PIPE_1] exited with rc={rc}, recovering to FREE state", flush=True)
            self.speak_oneway_blocking("抱歉呀，这次拿取遇到了一点小问题，请再叫我或者请现场工作人员帮忙看看哦。", tag_label="异常恢复")
            with self._lock:
                self.sm.reset_all()
            motion.start_async()

    def _run_live_multi_order_with_voice(self, flat_tags: List[str]) -> None:
        """多只玩偶(>1)锁单后：单进程依次抓取每只玩偶并调用 SAM3 自适应放置进篮子，0ms 预缓存精准同步播报 F51..F55 -> 回 FREE。"""
        tag_to_key = {"蓝色小牛": "cow", "黄色小鸡": "chick", "红色小老虎": "tiger"}
        key_to_tag = {"cow": "蓝色小牛", "chick": "黄色小鸡", "tiger": "红色小老虎"}
        keys = [tag_to_key.get(t, "cow") for t in flat_tags]
        # 严格对齐双臂实际物理抓取顺序（先左手抓的排前面，后右手抓的排后面），确保语音播报与实际动作 100% 一致！
        if len(keys) == 2:
            s = set(keys)
            if s == {"cow", "chick"}:
                keys = ["cow", "chick"]
            elif s == {"tiger", "chick"}:
                keys = ["tiger", "chick"]
            elif s == {"cow", "tiger"}:
                keys = ["cow", "tiger"]
            flat_tags = [key_to_tag[k] for k in keys]
        dolls_arg = ",".join(keys)
        # 0. 并行预合成所有件数的出发与抓到话术，触发时 0ms 零延迟开声
        prewarm_lines = []
        for i in range(len(flat_tags)):
            m1 = format_multi_depart(flat_tags, i)
            m2 = format_multi_grasped(flat_tags, i)
            if m1:
                prewarm_lines.append(m1)
            if m2:
                prewarm_lines.append(m2)
        self._prewarm_tts_lines(prewarm_lines)
        threading.Thread(target=self._ensure_sam3_ready, daemon=True).start()
        self._sync_showcase({"kind": "start", "dolls": keys, "delivery_mode": "basket", "request_text": " + ".join(flat_tags) + "（依次放入篮子自取）"})
        motion.mark_stopped_local()
        cmd = [
            "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", ROBOT_HOST,
            f"set -o pipefail; pkill -f '[g]1_upper_body_reception' 2>/dev/null || true; "
            f"pkill -f '[g]albot_reception' 2>/dev/null || true; sleep 0.15; "
            f"GALBOT_CONFIG_DIR=/userdata/config/pw1 LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu:/data/galbot/lib "
            f"PYTHONPATH=/data/galbot/lib python3 -u /home/galbot/g1_tools/g1_fast_doll_pipeline.py "
            f"--dolls {dolls_arg} --delivery-mode basket --max-retries 3 "
            f"2>&1 | grep -v --line-buffered NvMMLiteBlockCreate",
        ]
        depart_done = set()
        grasp_done = set()
        placements: List[Dict[str, str]] = []
        re_item = re.compile(r"\[ITEM\s+(\d+)/(\d+)\s+(START|GRASPED|PLACED_BASKET)\]")
        cur_idx = 0
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="ignore")
        assert proc.stdout is not None
        for line in proc.stdout:
            print("[LIVE_PIPE_N]", line.rstrip(), flush=True)
            if "[Step 3/7]" in line and cur_idx < len(keys):
                self._sync_showcase({"kind": "stage", "stage": "MOVE_B_TO_A", "doll": keys[cur_idx], "item_index": cur_idx + 1, "completed": len(placements)})
                if cur_idx == 0 and 0 not in depart_done and flat_tags:
                    depart_done.add(0)
                    msg0 = format_multi_depart(flat_tags, 0)
                    if msg0:
                        threading.Thread(target=self.speak_oneway_blocking, args=(msg0,), kwargs={"tag_label": "F51/F53出发(1)"}, daemon=True).start()
            elif "[Step 4/7]" in line and cur_idx < len(keys):
                self._sync_showcase({"kind": "stage", "stage": "GRASP", "doll": keys[cur_idx], "item_index": cur_idx + 1, "completed": len(placements)})
            elif "轮重试" in line and cur_idx < len(keys):
                m_ret = re.search(r"准备第\s*(\d+)/(\d+)\s*轮重试", line)
                nxt_att = int(m_ret.group(1)) if m_ret else 2
                self._sync_showcase({"kind": "stage", "stage": "GRASP_RETRY", "doll": keys[cur_idx], "attempt": nxt_att, "item_index": cur_idx + 1, "completed": len(placements)})
            elif "三路判别确认已夹住" in line and cur_idx not in grasp_done and cur_idx < len(flat_tags):
                # 夹爪刚确认夹住的瞬间立刻播报“抓到啦”
                grasp_done.add(cur_idx)
                self._sync_showcase({"kind": "stage", "stage": "GRASPED", "doll": keys[cur_idx], "item_index": cur_idx + 1, "completed": len(placements)})
                msg = format_multi_grasped(flat_tags, cur_idx)
                if msg:
                    threading.Thread(target=self.speak_oneway_blocking, args=(msg,), kwargs={"tag_label": f"F52/F54抓到({cur_idx+1})"}, daemon=True).start()
            elif "[Step 5/7]" in line and cur_idx < len(keys):
                self._sync_showcase({"kind": "stage", "stage": "MOVE_A_TO_B", "doll": keys[cur_idx], "item_index": cur_idx + 1, "completed": len(placements)})
            elif "[Step 6/7]" in line and cur_idx < len(keys):
                self._sync_showcase({"kind": "stage", "stage": "PLACE_BASKET", "doll": keys[cur_idx], "item_index": cur_idx + 1, "completed": len(placements)})
            m = re_item.search(line)
            if not m:
                continue
            idx = int(m.group(1)) - 1
            ev = m.group(3)
            if not (0 <= idx < len(flat_tags)):
                continue
            cur_idx = idx
            if ev == "START" and idx not in depart_done:
                depart_done.add(idx)
                self._sync_showcase({"kind": "stage", "stage": "MOVE_B_TO_A", "doll": keys[idx], "item_index": idx + 1, "completed": len(placements)})
                msg = format_multi_depart(flat_tags, idx)
                if msg:
                    threading.Thread(target=self.speak_oneway_blocking, args=(msg,), kwargs={"tag_label": f"F51/F53出发({idx+1})"}, daemon=True).start()
            elif ev == "GRASPED" and idx not in grasp_done:
                grasp_done.add(idx)
                self._sync_showcase({"kind": "stage", "stage": "GRASPED", "doll": keys[idx], "item_index": idx + 1, "completed": len(placements)})
                msg = format_multi_grasped(flat_tags, idx)
                if msg:
                    threading.Thread(target=self.speak_oneway_blocking, args=(msg,), kwargs={"tag_label": f"F52/F54抓到({idx+1})"}, daemon=True).start()
            elif ev == "PLACED_BASKET":
                placements.append({"toy_tag": flat_tags[idx], "spot": "basket"})
                self._sync_showcase({"kind": "stage", "stage": "PLACED", "doll": keys[idx], "item_index": idx + 1, "completed": len(placements)})
        rc = proc.wait()
        if rc == 0:
            self._sync_showcase({"kind": "stage", "stage": "COMPLETE", "doll": keys[-1], "item_index": len(keys), "completed": len(keys)})
            if not placements:
                placements = [{"toy_tag": t, "spot": "basket"} for t in flat_tags]
            pid, end_text = self.sm.begin_ending_playback(placements=placements)
            try:
                self.speak_oneway_blocking(end_text, tag_label="F55篮子结束语")
            finally:
                with self._lock:
                    if not (pid and self.sm.on_ending_played(pid)):
                        self.sm.reset_all()
            motion.start_async()
        else:
            self._sync_showcase({"kind": "stage", "stage": "FAILED", "doll": keys[min(cur_idx, len(keys)-1)], "item_index": cur_idx + 1, "completed": len(placements)})
            print(f"[LIVE_PIPE_N] exited with rc={rc}, placed={len(placements)}/{len(flat_tags)}", flush=True)
            if placements:
                self.speak_oneway_blocking(f"已经有{len(placements)}只放进篮子里啦，剩下的拿取遇到了一点小问题，请联系现场工作人员帮忙哦。", tag_label="部分完成恢复")
            else:
                self.speak_oneway_blocking("抱歉呀，这次拿取遇到了一点小问题，请再叫我或者请现场工作人员帮忙看看哦。", tag_label="异常恢复")
            with self._lock:
                self.sm.reset_all()
            motion.start_async()

    def process_audio_wav(self, wav_bytes: bytes, *, barge_in: bool = False, engine: Optional[str] = None, min_rms: float = 0.20) -> Dict[str, Any]:
        if not wav_bytes or len(wav_bytes) < 1000:
            return {"ok": False, "error": "录音太短，已忽略", "state": self.state_dict()}
        if not self._turn_lock.acquire(blocking=False):
            return {"ok": False, "error": "上一轮对话仍在处理中，已忽略并发音频", "state": self.state_dict()}
        try:
            with self._lock:
                if self.sm.mode in (self.sm.MODE_WAITING_LOCK, self.sm.MODE_EXECUTING, self.sm.MODE_ENDING_PLAYBACK):
                    return {"ok": False, "error": f"当前处于 {self.sm.mode} 单向播报期，已忽略插话", "state": self.state_dict()}
                if (not barge_in) and self.is_echo_blocked():
                    return {"ok": False, "error": "机器人播报/回声冷却中，已自动屏蔽自身声音", "state": self.state_dict()}
            eff_min_rms = max(0.0, min(0.80, float(min_rms)))
            # 必须在归一化放大之前计算原始录音最大帧 RMS，才能真实过滤音量 < 0.20 的环境底噪！
            _, max_rms = apply_noise_gate_16k(wav_bytes, min_rms=eff_min_rms)
            wav_16k, sec, peak = normalize_wav_16k(wav_bytes)
            print(f"[AudioTurn] recv wav: sec={sec}s raw_peak={peak} max_rms={max_rms:.3f} gate={eff_min_rms:.2f}", flush=True)
            if max_rms < eff_min_rms:
                return {
                    "ok": False,
                    "error": f"已自动降噪忽略（音量 {max_rms:.3f} 低于阈值 {eff_min_rms:.2f}）",
                    "state": self.state_dict(),
                }
            # 对通过门限的语音再做一次 30ms 帧级底噪抑制（静音段衰减 -24dB）
            wav_16k, _ = apply_noise_gate_16k(wav_16k, min_rms=0.0)
            if sec < 0.14 or peak < 180:
                return {
                    "ok": False,
                    "error": f"未检测到有效人声（时长 {sec}s，峰值 {peak}/32768），请靠近麦克风说话",
                    "state": self.state_dict(),
                }
            # 重要：绝不在 ASR 和回声校验之前盲目 speaker.stop()！
            # 先用 ~50ms 的 SenseVoice 确认是真实非回声人声，再在 process_text 中打断，彻底杜绝噪音/自回声把正在说的话拦腰截断。
            t0 = time.time()
            asr_text = self._asr_minicpm(wav_16k, engine=engine)
            t_asr = round(time.time() - t0, 2)
            print(f"[AudioTurn] ASR ({t_asr}s): {asr_text!r}", flush=True)
            if not asr_text:
                return {
                    "ok": False,
                    "error": f"ASR 返回空文本（时长 {sec}s，峰值 {peak}，耗时 {t_asr}s），请再清晰说一遍",
                    "asr_sec": t_asr,
                    "state": self.state_dict(),
                }
            if self._is_likely_self_echo(asr_text):
                print(f"[AudioTurn] Dropped self-echo: {asr_text!r}", flush=True)
                return {"ok": False, "error": f"已拦截机器人回声（{asr_text}）", "asr_sec": t_asr, "state": self.state_dict()}
            # 若识别结果过短且不是有效肯定/单字应答，不盲目乱推理，避免误解
            clean_chk = re.sub(r"[\s，,。！？!?、~～]", "", asr_text)
            if len(clean_chk) <= 1 and clean_chk not in ("好", "对", "嗯", "是", "行", "要"):
                return {
                    "ok": False,
                    "error": f"声音太短不清晰（识别为「{asr_text}」），请再完整说一遍",
                    "asr_sec": t_asr,
                    "state": self.state_dict(),
                }
            # 仅在确认收到有效非回声人声后才打断旧播报并准备回应
            if barge_in:
                self.speaker.stop()
            threading.Thread(target=notify_robot_bridge, args=("/speaking/prepare", {}), daemon=True).start()
            result = self.process_text(asr_text, source="pc_mic")
            result["asr_sec"] = t_asr
            result["audio_sec"] = sec
            result["audio_peak"] = peak
            return result
        finally:
            self._turn_lock.release()

    @staticmethod
    def _fast_exhibit_chat(text: str, cur_mode: str, cur_items: List[Dict[str, Any]]) -> Optional[dict]:
        """严格按《02 人设语音》P01–P57 精准直出高频标准人设问答（0ms），其余全部交由 vLLM + 完整知识库回答。"""
        s = re.sub(r"[\s，,。！？!?、~～]", "", text or "")
        if not s or len(s) > 26 or cur_items:
            return None
        # 若句中包含明确领取意愿词，不拦截，交给下单解析 / LLM
        if any(w in s for w in ("我要", "我想要", "我想领", "帮我抓", "帮我拿", "给我来", "给我拿", "带回家", "带走", "来一只", "来两只")):
            return None

        # P11 / P12 / P13：单款玩偶来历、工艺与故事介绍（优先于通用“介绍”）
        ask_story = any(k in s for k in ("介绍", "来历", "故事", "工艺", "特别", "讲讲", "说说", "怎么做的", "是什么", "背景"))
        if ask_story:
            if any(k in s for k in ("小牛", "蓝牛", "奶牛", "苗绣")):
                return {"action": "chat", "items": [], "pending_qty": 0, "reply": "你看它那对弯弯的小牛角，再看身上的彩色花纹。它这件蓝色小花衣，灵感就来自苗绣。苗绣是苗族的传统刺绣。绣娘用不同颜色的丝线，一针一针，把花朵、小鸟绣到布上，颜色好好看呀！"}
            if any(k in s for k in ("老虎", "小虎", "皮影", "胡子")):
                return {"action": "chat", "items": [], "pending_qty": 0, "reply": "这只红色小老虎的造型，灵感来自陕西的华县皮影。瞧它那两撇金胡子，像不像刚从戏台上跳下来？制作非遗皮影时，手艺人先刻出轮廓和花纹，再给它涂上颜色。灯一亮，隔着一块白幕，小老虎就能演戏啦！"}
            if any(k in s for k in ("小鸡", "黄鸡", "蛋壳")):
                return {"action": "chat", "items": [], "pending_qty": 0, "reply": "黄色小鸡毛茸茸的，手感软绵绵的，特别可爱！"}
            if any(k in s for k in ("你自己", "自己", "身份", "自我介绍")):
                return {"action": "chat", "items": [], "pending_qty": 0, "reply": "你好呀！我叫小盖，是银河通用 Galbot 机器人，也是芯枢未来展台的礼物派送员。今天你负责挑，我负责把礼物送到你面前！"}
            if any(k in s for k in ("礼物", "玩偶", "娃娃", "小伙伴")):
                return {"action": "chat", "items": [], "pending_qty": 0, "reply": "今天有三位小伙伴！蓝色小牛和红色小老虎来自杭州的非遗文创品牌“王的手创”。小牛的花衣裳借鉴了苗绣，小老虎像从皮影戏里跑出来的。还有一只黄色小鸡，毛茸茸的，特别可爱！"}

        # P01 / P22 / P23 / P24：名字、机器人本体与展台身份
        if any(k in s for k in ("什么机器人", "哪款机器人", "哪种机器人", "什么型号", "什么品牌", "哪个品牌")):
            return {"action": "chat", "items": [], "pending_qty": 0, "reply": "我是银河通用 Galbot 机器人，叫小盖，目前在芯枢未来展台为大家担任礼物派送员！"}
        if any(k in s for k in ("谁开发", "谁家的", "哪个公司", "哪家公司", "谁做的")):
            return {"action": "chat", "items": [], "pending_qty": 0, "reply": "我是银河通用 Galbot 机器人，在芯枢未来展台工作。今天我的任务就是给你送礼物！"}
        if any(k in s for k in ("你叫什么", "你的名字", "怎么称呼", "叫啥")):
            return {"action": "chat", "items": [], "pending_qty": 0, "reply": "我叫小盖！是芯枢未来展台的礼物派送员，很高兴认识你！"}
        if any(k in s for k in ("你是谁", "自我介绍")):
            return {"action": "chat", "items": [], "pending_qty": 0, "reply": "你好呀！我叫小盖，是银河通用 Galbot 机器人，也是芯枢未来展台的礼物派送员。今天你负责挑，我负责把礼物送到你面前！"}
        if any(k in s for k in ("你能做什么", "你会做什么", "有什么功能")):
            return {"action": "chat", "items": [], "pending_qty": 0, "reply": "我能陪你挑礼物，还能去展柜把你选的那只拿过来。"}

        # F02 / P03 / P27 / P28 / P39 / P41：常见展台问答
        if any(k in s for k in ("都有什么", "有什么玩偶", "有哪些玩偶", "有什么礼物", "有哪些礼物", "有什么可以选")):
            return {"action": "chat", "items": [], "pending_qty": 0, "reply": "有蓝色小牛、红色小老虎，还有黄色小鸡。你想要哪一只呀？"}
        if any(k in s for k in ("要几个", "拿几个", "拿几只", "要几只", "最多能拿", "可以拿两只吗", "可以要两个吗")):
            return {"action": "chat", "items": [], "pending_qty": 0, "reply": "可以选一只，也可以选两只。选两只的话，挑一样的也行，挑不同的也行！选一只，我就亲手递给你。选两只，我会一趟拿一只。等我都放好了，你再从篮子里拿。"}
        if "非遗" in s and any(k in s for k in ("什么", "意思", "是谁")):
            return {"action": "chat", "items": [], "pending_qty": 0, "reply": "就是大家一代一代传下来的手艺和本领呀。像绣花、演皮影戏，都有人教，也有人学。"}
        if "杭州" in s:
            return {"action": "chat", "items": [], "pending_qty": 0, "reply": "小牛和小老虎来自杭州的“王的手创”。他们把传统的花纹和造型，用在了这些小玩偶身上。"}
        if any(k in s for k in ("哪只手", "左手还是右手")):
            return {"action": "chat", "items": [], "pending_qty": 0, "reply": "左手呀！拿玩偶、递礼物，都是这只手的活儿。"}
        if any(k in s for k in ("要钱吗", "多少钱", "收费吗", "怎么领")):
            return {"action": "chat", "items": [], "pending_qty": 0, "reply": "怎么领取，可以问问现场的工作人员。想了解玩偶，我来给你介绍！"}

        # P21 / P51 / P57：简单寒暄与道别
        if s in ("你好", "你好呀", "哈喽", "嗨", "嗨机器人", "小盖你好", "你好小盖", "小盖"):
            return {"action": "chat", "items": [], "pending_qty": 0, "reply": "你好呀！今天我在这儿给大家送礼物。"}
        if any(k in s for k in ("谢谢", "感谢", "多谢", "辛苦啦", "辛苦了")):
            return {"action": "chat", "items": [], "pending_qty": 0, "reply": "不客气！希望你喜欢这份礼物！"}
        if any(k in s for k in ("再见", "拜拜", "先走了")):
            return {"action": "chat", "items": [], "pending_qty": 0, "reply": "拜拜！祝你今天玩得开心！"}
        return None

    def process_text(self, text: str, source: str = "text") -> Dict[str, Any]:
        text = (text or "").strip()
        if not text:
            raise ValueError("输入文本为空")
        with self._lock:
            if self.sm.mode in (self.sm.MODE_WAITING_LOCK, self.sm.MODE_EXECUTING, self.sm.MODE_ENDING_PLAYBACK):
                return {"ok": False, "error": f"当前处于 {self.sm.mode} 单向播报期，暂不响应业务对话", "state": self.state_dict()}
            self._gen += 1
            gen = self._gen
            cur_mode = self.sm.mode
            cur_items = deepcopy(self.sm.items)
            cur_pqty = self.sm.pending_qty
            messages = self.sm.build_llm_messages(text)

        self.speaker.stop()
        self._sync_showcase({"kind": "chat", "role": "user", "text": text, "turn_id": f"T-{gen}"})
        threading.Thread(target=notify_robot_bridge, args=("/speaking/prepare", {}), daemon=True).start()

        t0 = time.time()
        parsed = fast_parse_order_turn(text, mode=cur_mode, current_items=cur_items, pending_qty=cur_pqty)
        if parsed is None:
            parsed = self._fast_exhibit_chat(text, cur_mode, cur_items)
        if parsed is None:
            parsed = self._interpret_qwen4(messages)
        t_llm = round(time.time() - t0, 3)

        with self._lock:
            if gen != self._gen:
                return {"ok": False, "interrupted": True, "state": self.state_dict()}
            out = self.sm.on_user_turn(text, parsed)
            turn_id = self.sm.turn_id

        # 异步同步 HALO 草稿/弃单
        if out.get("propose_draft"):
            self._halo_post("/api/v1/halo/desk/drafts/propose", out["propose_draft"])
        if out.get("discard_draft"):
            self._halo_post("/api/v1/halo/desk/drafts/discard", out["discard_draft"])

        # 若触发有效确认提交 -> 立即锁单并 0ms 异步拉起真机链路（HALO 上报改为后台线程，零等待！）
        if out.get("submit_order"):
            order_id = f"live-{out['submit_order']['submission_id'][:8]}"
            threading.Thread(
                target=self._halo_post,
                args=("/api/v1/halo/desk/orders/submit", out["submit_order"]),
                daemon=True,
            ).start()
            with self._lock:
                lock_info = self.sm.on_order_locked(order_id)
                flat = lock_info["items_flat"]
                auto_live = self.auto_exec_live

            if auto_live and len(flat) == 1:
                threading.Thread(target=self._run_live_single_order_with_voice, args=(flat[0],), daemon=True).start()
                return {
                    "ok": True,
                    "turn_id": turn_id,
                    "user_text": text,
                    "action": "order_locked_live",
                    "reply": f"[已锁单 {order_id}] 正在启动单件真机抓取与手递交付 ({flat[0]})...",
                    "llm_sec": t_llm,
                    "tts_sec": 0.0,
                    "state": self.state_dict(),
                }
            if auto_live and len(flat) > 1:
                threading.Thread(target=self._run_live_multi_order_with_voice, args=(list(flat),), daemon=True).start()
                return {
                    "ok": True,
                    "turn_id": turn_id,
                    "user_text": text,
                    "action": "order_locked_live_basket",
                    "reply": f"[已锁单 {order_id}] 正在启动多件真机依次抓取并放入篮子 ({' + '.join(flat)})...",
                    "llm_sec": t_llm,
                    "tts_sec": 0.0,
                    "state": self.state_dict(),
                }
            # 预览模式：锁单后按 F41 / F51 播出发语
            depart_text = F41_DEPART if len(flat) == 1 else format_multi_depart(flat, 0)
            return self._finish_turn(gen, turn_id, text, "confirm_locked", depart_text, None, source, t_llm)

        return self._finish_turn(gen, turn_id, text, out["action"], out["reply"], out["prompt_id"], source, t_llm)

    @staticmethod
    def _split_tts_chunks(text: str) -> List[str]:
        """整段单次合成并单路播放，彻底消除分段切换导致的重音、叠音与断句卡顿。"""
        text = (text or "").strip()
        return [text] if text else []

    def _finish_turn(
        self,
        gen: int,
        turn_id: int,
        user_text: str,
        action: str,
        reply: str,
        prompt_id: Optional[str],
        source: str,
        llm_sec: float,
    ) -> Dict[str, Any]:
        clean_reply = (reply or "").strip()
        with self._tts_cache_lock:
            cached_wav = self._tts_cache.get(clean_reply)

        t0 = time.time()
        first_pcm_chunk: Optional[bytes] = None
        pcm_stream_iter = None
        if cached_wav is not None:
            t_tts_first = 0.0
        else:
            # 真流式 CosyVoice-300M-SFT：仅等待首块 PCM 到达（~0.6-1.0s）即刻返回并边合成边播！
            try:
                pcm_stream_iter = _AGIBOT_TTS.iter_pcm_stream(clean_reply)
                first_pcm_chunk = next(pcm_stream_iter, None)
                if not first_pcm_chunk:
                    raise RuntimeError("empty first PCM chunk")
            except Exception as exc:
                print(f"[TTS Stream] fallback to buffered WAV: {exc}", flush=True)
                pcm_stream_iter = None
                cached_wav = self._tts_qwen3(clean_reply)
            t_tts_first = round(time.time() - t0, 2)

        robot_action = pick_semantic_action(action, reply, user_text)

        with self._lock:
            if gen != self._gen:
                return {"ok": False, "interrupted": True, "state": self.state_dict()}
            self.history.append(
                {
                    "turn_id": turn_id,
                    "source": source,
                    "user": user_text,
                    "action": action,
                    "robot_action": robot_action,
                    "reply": reply,
                    "items": deepcopy(self.sm.items),
                    "prompt_id": prompt_id,
                    "llm_sec": llm_sec,
                    "tts_sec": t_tts_first,
                    "playback": "playing",
                }
            )
            hist_idx = len(self.history) - 1

        def _pipeline_worker():
            with self._speak_serial_lock:
                self._sync_showcase({"kind": "chat", "role": "assistant", "text": reply, "status": "SPEAKING", "turn_id": f"T-{gen}"})
                with self._lock:
                    self._tts_pipeline_active = True
                    self._last_spoken_text = reply
                completed = True
                try:
                    notify_robot_bridge("/speaking/start", {"action": robot_action})
                    if cached_wav is not None:
                        with self._lock:
                            still_cur = (gen == self._gen)
                        completed = self.speaker.play_wav_blocking(cached_wav) if still_cur else False
                    else:
                        def _chained():
                            if first_pcm_chunk:
                                yield first_pcm_chunk
                            if pcm_stream_iter is not None:
                                for ck in pcm_stream_iter:
                                    yield ck

                        def _aborted() -> bool:
                            with self._lock:
                                return gen != self._gen

                        ok, full_pcm = self.speaker.play_pcm_stream_blocking(_chained(), sample_rate=16000, check_abort=_aborted)
                        completed = ok
                        # 完整播完后把 WAV 缓存进内存，后续重复问到同一人设话术直接 0.00s 秒回！
                        if ok and full_pcm and clean_reply and len(self._tts_cache) < 64:
                            buf = io.BytesIO()
                            with wave.open(buf, "wb") as wf:
                                wf.setnchannels(1)
                                wf.setsampwidth(2)
                                wf.setframerate(16000)
                                wf.writeframes(full_pcm)
                            with self._tts_cache_lock:
                                self._tts_cache[clean_reply] = buf.getvalue()

                    notify_robot_bridge("/speaking/stop", {})
                finally:
                    with self._lock:
                        self._tts_pipeline_active = False
                        self._speak_cooldown_until = time.time() + 0.55
                    self._sync_showcase({"kind": "chat", "role": "assistant", "text": reply, "status": "COMPLETED", "turn_id": f"T-{gen}"})

            with self._lock:
                still_valid = completed and (gen == self._gen)
                if 0 <= hist_idx < len(self.history):
                    self.history[hist_idx]["playback"] = "done" if still_valid else "interrupted"
                receipt = self.sm.on_confirm_prompt_played(prompt_id) if (still_valid and prompt_id) else None
            if receipt:
                self._halo_post(
                    "/api/v1/halo/desk/confirmations/presented",
                    {
                        "session_id": receipt[0],
                        "draft_id": receipt[1],
                        "turn_id": receipt[3],
                        "revision": receipt[2],
                        "prompt_id": receipt[4],
                    },
                )

        threading.Thread(target=_pipeline_worker, daemon=True).start()
        return {
            "ok": True,
            "turn_id": turn_id,
            "user_text": user_text,
            "action": action,
            "reply": reply,
            "llm_sec": llm_sec,
            "tts_sec": t_tts_first,
            "state": self.state_dict(),
        }


app = FastAPI(title="Xiaogai Unified Voice + Motion Console")
speaker = RobotSpeakerController()
session = DeskVoiceSession(speaker)
AUTO_START_MOTION = os.getenv("XIAOGAI_AUTO_START_MOTION", "1").strip().lower() in ("1", "true", "yes")


class RobotMotionController:
    """统一控制机器人 192.168.31.167 的上身动作（锁腿高 GALBOT_LOCK_LEG=1 + 静音 GALBOT_SILENT_AUDIO=1）。"""

    def __init__(self, robot_host: str = ROBOT_HOST):
        self.robot_host = robot_host
        self._lock = threading.Lock()
        self._starting = False
        self._last_status: Dict[str, Any] = {"running": False, "active": False, "starting": False}

    def start_async(self) -> Dict[str, Any]:
        with self._lock:
            if self._starting:
                return {"ok": True, "message": "上身动作正在启动中（约25-30秒）..."}
            self._starting = True

        def _worker():
            try:
                cmd = (
                    "if ! pgrep -f '[g]1_upper_body_reception' >/dev/null 2>&1; then "
                    "setsid -f bash /home/galbot/g1_tools/start_xiaogai_reception.sh "
                    "</dev/null >/tmp/xiaogai_reception_unified.log 2>&1; "
                    "fi"
                )
                subprocess.run(
                    ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", self.robot_host, cmd],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=15,
                )
            except Exception as exc:
                print(f"[RobotMotion] start failed: {exc}", flush=True)
            finally:
                with self._lock:
                    self._starting = False

        threading.Thread(target=_worker, daemon=True).start()
        return {"ok": True, "message": "已下发启动指令（纯 SDK 上身迎宾，锁腿部高度、零音频抢权，约 2-3 秒就绪）"}

    def mark_stopped_local(self) -> None:
        with self._lock:
            self._starting = False
            self._last_status = {"running": False, "active": False, "starting": False}

    def stop(self) -> Dict[str, Any]:
        try:
            subprocess.run(
                [
                    "ssh",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "ConnectTimeout=5",
                    self.robot_host,
                    "pkill -f '[g]1_upper_body_reception' 2>/dev/null || true; pkill -f '[g]albot_reception' 2>/dev/null || true; sleep 0.6",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=8,
            )
            with self._lock:
                self._starting = False
                self._last_status = {"running": False, "active": False, "starting": False}
            return {"ok": True, "message": "已停止机器人上身动作并释放控制权"}
        except Exception as exc:
            return {"ok": False, "message": f"停止失败: {exc}"}

    def query_status(self) -> Dict[str, Any]:
        active = False
        vision_ready = False
        person_present = False
        try:
            with urllib.request.urlopen(f"{ROBOT_BRIDGE_URL}/status", timeout=1.5) as r:
                st = json.loads(r.read().decode("utf-8", "ignore"))
                active = bool(st.get("active"))
                vision_ready = bool(st.get("vision_ready"))
                person_present = bool(st.get("person_present"))
        except Exception:
            pass
        with self._lock:
            self._last_status = {
                "running": active,
                "active": active,
                "starting": (not active) and self._starting,
                "vision_ready": vision_ready,
                "person_present": person_present,
            }
            return dict(self._last_status)


motion = RobotMotionController()


# 仿官方 reception 模式的待机巡视语音池（使用我们自己的展台话术与统一男声音色）
IDLE_PATROL_GAP_SEC = float(os.getenv("XIAOGAI_IDLE_PATROL_GAP_SEC", "35.0"))
ENABLE_IDLE_PATROL_VOICE = os.getenv("XIAOGAI_IDLE_PATROL_VOICE", "1").strip() not in ("0", "false", "False")

VISION_ARRIVAL_GREETINGS = [
    "欢迎来到杭州人形机器人赛训基地！我是礼物派送员小盖，这里有蓝色小牛、红色小老虎和黄色小鸡，快来挑选一只喜欢的礼物吧！",
    "哈喽，欢迎来到杭州人形机器人赛训基地！我是小盖，可以现场为你抓取蓝色小牛、红色小老虎或黄色小鸡，想挑哪份礼物带回家呀？",
    "你好呀，欢迎来到杭州人形机器人赛训基地！我是小盖，快来看看蓝色小牛、红色小老虎和黄色小鸡，喜欢哪一只直接告诉我，我帮你抓哦！",
]

VISION_WAVE_GREETINGS = [
    "嗨，看到你朝我挥手啦！欢迎来到杭州人形机器人赛训基地，我是小盖，快来挑一只喜欢的礼物让我帮你抓吧！",
    "哈喽，欢迎来到杭州人形机器人赛训基地！我是礼物派送员小盖，这里有蓝色小牛、红色小老虎和黄色小鸡，快来挑选礼物吧！",
]


def _build_personalized_greeting(reason: str, features: dict, idx: int) -> str:
    """结合眼前顾客的上衣颜色与眼镜视觉特征生成有针对性的自然迎宾问候语。"""
    color = str((features or {}).get("clothes_color") or "").strip()
    glasses = bool((features or {}).get("wearing_glasses"))
    if color and glasses:
        if reason == "person_waved":
            return f"嗨，这位穿{color}衣服、戴眼镜的朋友！欢迎来到杭州人形机器人赛训基地，我是小盖，快来挑一只喜欢的礼物带回家吧！"
        templates = [
            f"哈喽，这位穿{color}衣服、戴眼镜的朋友，欢迎来到杭州人形机器人赛训基地！我是小盖，这里有蓝色小牛、红色小老虎和黄色小鸡，快来挑选喜欢的礼物吧！",
            f"你好呀，穿{color}衣服、戴眼镜的朋友！欢迎来到杭州人形机器人赛训基地，今天可以现场帮你抓一份纪念礼物，想挑哪一款呀？",
        ]
        return templates[idx % len(templates)]
    if color:
        if reason == "person_waved":
            return f"嗨，穿{color}衣服的朋友，看到你向我挥手啦！欢迎来到杭州人形机器人赛训基地，我是小盖，快来挑一只喜欢的礼物带回家吧！"
        templates = [
            f"你好呀，这位穿{color}衣服的朋友！欢迎来到杭州人形机器人赛训基地，我是小盖，这里有蓝色小牛、红色小老虎和黄色小鸡，快来挑选一份喜欢的礼物吧！",
            f"哈喽，穿{color}衣服的朋友！欢迎来到杭州人形机器人赛训基地，我是小盖，可以现场为你抓取可爱的小玩偶，快来挑一只吧！",
        ]
        return templates[idx % len(templates)]
    if glasses:
        if reason == "person_waved":
            return "嗨，戴眼镜的朋友，看到你朝我挥手啦！欢迎来到杭州人形机器人赛训基地，我是小盖，快来挑一只喜欢的礼物让我帮你抓吧！"
        return "哈喽，这位戴眼镜的朋友！欢迎来到杭州人形机器人赛训基地，我是小盖，这里有蓝色小牛、红色小老虎和黄色小鸡，快来挑选一份喜欢的礼物吧！"
    if reason == "person_waved":
        return VISION_WAVE_GREETINGS[idx % len(VISION_WAVE_GREETINGS)]
    return VISION_ARRIVAL_GREETINGS[idx % len(VISION_ARRIVAL_GREETINGS)]

IDLE_PATROL_LINES = [
    ("欢迎来到杭州人形机器人赛训基地！我这里有可爱的蓝色小牛、红色小老虎和黄色小鸡，快来挑选一份喜欢的礼物吧！", "patrol_wave"),
    ("欢迎来到杭州人形机器人赛训基地！路过的朋友要不要来挑一只纪念礼物呀？我可以现场为你抓取，亲手递给你或者放进篮子里哦！", "patrol_invite"),
    ("大家好，欢迎来到杭州人形机器人赛训基地！我是芯枢未来展台的礼物派送员小盖，快来挑选一只喜欢的玩偶礼物吧！", "double_greet"),
    ("展台上的蓝色小牛、红色小老虎和黄色小鸡都在等你带回家呢，欢迎来挑一份喜欢的礼物哦！", "patrol_invite"),
]


def _vision_greet_poll_loop():
    """后台自主迎宾与待机巡视线程（仿官方 reception 交互模式，全程使用统一小盖男声）：
    1. 视觉检测到新顾客到来或顾客挥手 -> 立即主动问候
    2. 长时间空闲无交互（默认 35s）-> 自动进入待机巡视模式，轮换播报展台揽客语音 + 礼仪动作
    """
    last_greet_seq = -1
    last_spoke_ts = time.time()
    last_turn_seen = -1
    arrival_idx = 0
    wave_idx = 0
    patrol_idx = 0
    while True:
        time.sleep(0.8)
        now = time.time()
        with session._lock:
            cur_turn = session.sm.turn_id
            mode = session.sm.mode
            has_items = bool(session.sm.items)
            busy = session._tts_pipeline_active or session.is_echo_blocked()
        if cur_turn != last_turn_seen:
            last_turn_seen = cur_turn
            last_spoke_ts = now
        if busy:
            last_spoke_ts = now

        # 1) 轮询机器人 8799/status 视觉迎宾事件
        bridge_active = False
        try:
            with urllib.request.urlopen(f"{ROBOT_BRIDGE_URL}/status", timeout=1.5) as r:
                st = json.loads(r.read().decode("utf-8", "ignore"))
            bridge_active = bool(st.get("active"))
        except Exception:
            st = {}

        if bridge_active:
            seq = int(st.get("greet_seq") or 0)
            p_feats = st.get("last_greet_features") if isinstance(st.get("last_greet_features"), dict) else {}
            if not p_feats.get("clothes_color") and not p_feats.get("wearing_glasses"):
                pf2 = st.get("person_features") if isinstance(st.get("person_features"), dict) else {}
                if pf2:
                    p_feats = pf2
            if last_greet_seq < 0:
                last_greet_seq = max(0, seq - 1) if (st.get("person_present") and seq > 0) else seq
            elif seq < last_greet_seq:
                # 机器人端 8799 迎宾进程重启后 greet_seq 归零 -> 立即重置计数，防止永远失灵！
                last_greet_seq = 0
            if seq > last_greet_seq:
                last_greet_seq = seq
                reason = str(st.get("last_greet_reason") or "person_arrived")
                can_greet = (
                    (mode == session.sm.MODE_FREE or (mode == session.sm.MODE_ORDERING and not has_items))
                    and not busy
                    and (now - last_spoke_ts >= 3.0)
                )
                if can_greet:
                    last_spoke_ts = now
                    if reason == "person_waved":
                        msg = _build_personalized_greeting(reason, p_feats, wave_idx)
                        wave_idx += 1
                        tag = "视觉挥手个性回应"
                    else:
                        msg = _build_personalized_greeting(reason, p_feats, arrival_idx)
                        arrival_idx += 1
                        tag = "视觉特征个性迎宾"
                    print(f"[VisionGreet] {tag} feats={p_feats}: {msg}", flush=True)
                    threading.Thread(
                        target=session.speak_oneway_blocking,
                        args=(msg,),
                        kwargs={"robot_action": "double_greet", "tag_label": tag},
                        daemon=True,
                    ).start()
                    continue

        # 2) 空闲待机巡视揽客（仿官方 reception_gap，默认每 35s 轮换播报一次并配合自然巡视动作）
        if (
            ENABLE_IDLE_PATROL_VOICE
            and bridge_active
            and mode == session.sm.MODE_FREE
            and not busy
            and (now - last_spoke_ts >= IDLE_PATROL_GAP_SEC)
        ):
            last_spoke_ts = now
            line, act = IDLE_PATROL_LINES[patrol_idx % len(IDLE_PATROL_LINES)]
            patrol_idx += 1
            print(f"[IdlePatrol] ({act}) {line}", flush=True)
            threading.Thread(
                target=session.speak_oneway_blocking,
                args=(line,),
                kwargs={"robot_action": act, "tag_label": "待机巡视揽客"},
                daemon=True,
            ).start()


@app.on_event("startup")
def _on_startup():
    if AUTO_START_MOTION:
        print("[UnifiedConsole] Auto-starting robot upper-body motion (leg height locked)...", flush=True)
        motion.start_async()
    threading.Thread(target=_vision_greet_poll_loop, daemon=True).start()


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML_PAGE


@app.get("/api/state")
def get_state():
    return JSONResponse(session.state_dict())


@app.get("/api/health")
def health():
    out = {}
    if VOICE_BACKEND == "agibot":
        out["asr"] = bool(_AGIBOT_ASR.health().get("ok"))
        out["tts"] = bool(_AGIBOT_TTS.health().get("ok"))
        checks = [
            ("qwen4", f"{QWEN_BASE}/v1/models"),
            ("halo", f"{HALO_BASE}/api/v1/halo/desk/state"),
        ]
    else:
        checks = [
            ("qwen4", f"{QWEN_BASE}/v1/models"),
            ("asr", f"{ASR_BASE}/health"),
            ("tts", f"{TTS_BASE}/health"),
            ("halo", f"{HALO_BASE}/api/v1/halo/desk/state"),
        ]
    for name, url in checks:
        try:
            with urllib.request.urlopen(url, timeout=2.5) as r:
                out[name] = r.status == 200
        except Exception:
            out[name] = False
    mstat = motion.query_status()
    return JSONResponse({
        "ok": True,
        "voice_backend": VOICE_BACKEND,
        "services": out,
        "motion": mstat,
        "robot": ROBOT_HOST,
        "sink": ROBOT_SINK,
    })


@app.post("/api/motion/start")
def motion_start():
    return JSONResponse(motion.start_async())


@app.post("/api/motion/stop")
def motion_stop():
    return JSONResponse(motion.stop())


_VOICE_DIR = Path(__file__).resolve().parent
_SCRIPTS_DIR = Path(os.getenv("G1_SCRIPTS_DIR", "") or str(_VOICE_DIR.parent / "scripts"))
PIPELINE_CMDS = {
    "cow": str(_SCRIPTS_DIR / "一键全流程_抓蓝色小牛并交付.cmd"),
    "chick": str(_SCRIPTS_DIR / "一键全流程_抓黄色小鸡并交付.cmd"),
    "tiger": str(_SCRIPTS_DIR / "一键全流程_抓红色小老虎并交付.cmd"),
}


@app.post("/api/pipeline/start")
async def pipeline_start(request: Request):
    body = await request.json()
    doll = str(body.get("doll") or "").strip().lower()
    cmd_path = PIPELINE_CMDS.get(doll)
    if not cmd_path or not os.path.exists(cmd_path):
        raise HTTPException(status_code=400, detail=f"无效玩偶类型或脚本不存在: {doll}")
    try:
        subprocess.Popen(
            ["cmd", "/c", "start", "", cmd_path],
            shell=False,
        )
        return JSONResponse({"ok": True, "doll": doll, "message": f"已在新窗口启动全流程链路 ({doll})"})
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/volume")
async def set_volume(request: Request):
    body = await request.json()
    scale = max(0.3, min(2.0, float(body.get("scale", 1.0))))
    speaker.volume_scale = scale
    return JSONResponse({"ok": True, "scale": scale})


@app.post("/api/audio_turn")
async def audio_turn(request: Request):
    wav_bytes = await request.body()
    barge_in = request.query_params.get("barge_in", "0") == "1"
    engine = request.query_params.get("engine") or None
    try:
        min_rms = float(request.query_params.get("min_rms", "0.20"))
    except ValueError:
        min_rms = 0.20
    try:
        res = await asyncio.to_thread(session.process_audio_wav, wav_bytes, barge_in=barge_in, engine=engine, min_rms=min_rms)
        return JSONResponse(res)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/text_turn")
async def text_turn(request: Request):
    body = await request.json()
    try:
        res = await asyncio.to_thread(session.process_text, body.get("text", ""), source="text")
        return JSONResponse(res)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/interrupt")
def interrupt():
    return JSONResponse({"ok": True, "state": session.interrupt()})


@app.post("/api/reset")
def reset():
    return JSONResponse({"ok": True, "state": session.reset()})


@app.post("/api/greeting/p00")
def greeting_p00():
    return JSONResponse(session.trigger_p00())


@app.post("/api/demo/delivery_voice")
def demo_delivery_voice():
    return JSONResponse(session.run_simulated_delivery_voice())


@app.post("/api/auto_exec")
async def set_auto_exec(request: Request):
    body = await request.json()
    session.auto_exec_live = bool(body.get("enabled", False))
    return JSONResponse({"ok": True, "auto_exec_live": session.auto_exec_live})


HTML_PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>小盖实时语音控制台（电脑麦实时VAD → 机器人扬声器）</title>
<style>
  body { font-family: "Microsoft YaHei", system-ui, sans-serif; background:#0f172a; color:#e2e8f0; margin:0; padding:20px; }
  .wrap { max-width: 960px; margin: 0 auto; }
  .card { background:#1e293b; border:1px solid #334155; border-radius:14px; padding:18px; margin-bottom:16px; }
  h1 { margin:0 0 6px; font-size:20px; }
  .sub { color:#94a3b8; font-size:13px; margin-bottom:12px; }
  .badges { display:flex; gap:8px; flex-wrap:wrap; margin-bottom:12px; }
  .badge { padding:4px 10px; border-radius:999px; font-size:12px; background:#334155; }
  .ok { background:#065f46; color:#a7f3d0; }
  .warn { background:#7c2d12; color:#fed7aa; }
  .controls { display:flex; gap:10px; flex-wrap:wrap; align-items:center; margin-bottom:12px; }
  button { border:none; border-radius:10px; padding:11px 16px; font-size:14px; font-weight:600; cursor:pointer; color:#fff; }
  #btnLive { background:#16a34a; min-width:200px; }
  #btnLive.on { background:#dc2626; animation: pulse 1.2s infinite; }
  #btnStop { background:#d97706; }
  #btnReset { background:#475569; }
  @keyframes pulse { 0%,100% { opacity:1; } 50% { opacity:.8; } }
  .mic-bar { display:flex; gap:12px; flex-wrap:wrap; align-items:center; background:#0f172a; padding:10px 14px; border-radius:10px; margin-bottom:12px; font-size:13px; }
  select { background:#1e293b; color:#f8fafc; border:1px solid #475569; border-radius:8px; padding:6px 10px; max-width:300px; }
  .meter-wrap { width:180px; height:12px; background:#334155; border-radius:6px; overflow:hidden; position:relative; }
  .meter-fill { height:100%; width:0%; background:#22c55e; transition:width 60ms linear; }
  .meter-fill.hot { background:#ef4444; }
  .row { display:flex; gap:10px; margin-top:10px; }
  input[type=text] { flex:1; padding:10px 14px; border-radius:10px; border:1px solid #475569; background:#0f172a; color:#f8fafc; font-size:14px; }
  #btnSend { background:#0ea5e9; }
  .draft { background:#0f172a; border-radius:10px; padding:12px; font-size:14px; }
  .log { max-height: 400px; overflow-y:auto; display:flex; flex-direction:column; gap:10px; }
  .msg { background:#0f172a; border:1px solid #334155; border-radius:10px; padding:12px; }
  .msg .u { color:#38bdf8; font-weight:600; }
  .msg .a { color:#a7f3d0; margin-top:6px; font-size:15px; }
  .msg .meta { color:#94a3b8; font-size:12px; margin-top:6px; }
  #status { margin-top:10px; color:#fbbf24; font-size:14px; min-height:20px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <h1>小盖语音迎宾一体控制台（芯枢未来展台 · 实时语音 + 上身动作）</h1>
    <div class="sub">输入：电脑麦实时 VAD（智元 SenseVoiceSmall / 流式 Paraformer） ｜ 推理：Qwen4 + 智元 CosyVoice-300M-SFT ｜ 输出：机器人扬声器 ｜ 动作：自动开启上身迎宾（腿部高度锁定）</div>
    <div class="badges" id="badges"></div>

    <div class="mic-bar">
      <span>识别引擎：</span>
      <select id="asrMode">
        <option value="sensevoice" selected>智元 SenseVoiceSmall (37 GPU · 整段高准+热词)</option>
        <option value="paraformer">智元 流式 Paraformer (37 GPU · 流式分片)</option>
        <option value="webspeech">浏览器识别 (WebSpeech，需可连谷歌)</option>
      </select>
      <span>麦克风：</span>
      <select id="micSelect"><option value="">系统默认麦克风</option></select>
      <span>实时音量：</span>
      <div class="meter-wrap"><div class="meter-fill" id="meterFill"></div></div>
      <span id="rmsVal">0.000</span>
      <span>触发阈值(降噪门限)：</span>
      <input id="threshSlider" type="range" min="0.01" max="0.50" step="0.01" value="0.20" style="width:100px;" />
      <span id="threshVal">0.20</span>
      <span>播报音量：</span>
      <input id="volSlider" type="range" min="0.4" max="1.6" step="0.1" value="1.0" style="width:80px;" />
      <span id="volVal">1.0x</span>
      <label><input id="chkBargeIn" type="checkbox" /> 自动监听高阈值打断(易被大音量自断；推荐直接按住空格键秒打断)</label>
    </div>

    <div class="controls">
      <button id="btnLive">🎙️ 开启实时对话（自动监听）</button>
      <button id="btnPtt" style="background:#2563eb;">🎤 按住说话（或按住空格键 · 零误触发）</button>
      <button id="btnGreet" style="background:#0d9488;">👋 迎宾 P00</button>
      <button id="btnDemoEnd" style="background:#6366f1;">🧪 播报交付与结束语</button>
      <button id="btnStop">⏹️ 打断机器人播报</button>
      <button id="btnReset">🔄 新建会话</button>
      <button id="btnMotionStart" style="background:#7c3aed;">🤖 开启上身动作</button>
      <button id="btnMotionStop" style="background:#b91c1c;">🛑 停止上身动作</button>
      <label style="font-size:13px;"><input id="chkAutoExec" type="checkbox" checked /> 锁单后自动真机执行(单只手递 / 多只放篮子)</label>
    </div>
    <div class="controls">
      <span style="font-size:13px;color:#94a3b8;">一键全流程抓取与交付：</span>
      <button id="btnPipeCow" style="background:#0284c7;">🐮 抓蓝色小牛并交付</button>
      <button id="btnPipeChick" style="background:#ca8a04;">🐥 抓黄色小鸡并交付</button>
      <button id="btnPipeTiger" style="background:#ea580c;">🐯 抓红色小老虎并交付</button>
    </div>

    <div class="row">
      <input id="txtInput" type="text" placeholder="也可直接输入文字测试（回车发送），例如：你好呀，你是谁？ / 我要一只蓝色小牛" />
      <button id="btnSend">发送文字</button>
    </div>
    <div id="status">点击“开启实时对话”后直接对电脑说话即可，说完停顿约 0.8 秒自动发送并由机器人扬声器播报。</div>
  </div>

  <div class="card">
    <div style="font-weight:600;margin-bottom:8px;">当前订单草稿 &amp; 播报回执状态</div>
    <div class="draft" id="draftBox">加载中...</div>
  </div>

  <div class="card">
    <div style="font-weight:600;margin-bottom:8px;">对话记录</div>
    <div class="log" id="logBox"></div>
  </div>
</div>

<script>
let liveOn = false, audioCtx = null, mediaStream = null, processor = null, speechRec = null;
let inSpeech = false, speechStartMs = 0, lastVoiceMs = 0, micMuteUntilMs = 0;
let preRoll = [], speechChunks = [], sending = false, robotSpeaking = false;

async function listMics() {
  try {
    const devs = await navigator.mediaDevices.enumerateDevices();
    const sel = document.getElementById('micSelect');
    const cur = sel.value;
    const mics = devs.filter(d => d.kind === 'audioinput');
    sel.innerHTML = '<option value="">系统默认麦克风</option>' +
      mics.map((m, i) => `<option value="${m.deviceId}">${m.label || ('麦克风 ' + (i+1))}</option>`).join('');
    if (cur) sel.value = cur;
  } catch {}
}

function encodeWAV16k(chunksArr, sampleRate) {
  const totalLen = chunksArr.reduce((a, c) => a + c.length, 0);
  const merged = new Float32Array(totalLen);
  let off = 0;
  for (const c of chunksArr) { merged.set(c, off); off += c.length; }
  const targetRate = 16000;
  let data = merged;
  if (sampleRate !== targetRate) {
    // 抗混叠均值降采样（修复原最近邻抽样导致的辅音失真和识别率暴跌！）
    const ratio = sampleRate / targetRate;
    const newLen = Math.floor(merged.length / ratio);
    data = new Float32Array(newLen);
    for (let i = 0; i < newLen; i++) {
      const start = Math.floor(i * ratio);
      const end = Math.min(merged.length, Math.max(start + 1, Math.floor((i + 1) * ratio)));
      let acc = 0;
      for (let j = start; j < end; j++) acc += merged[j];
      data[i] = acc / (end - start);
    }
  }
  const buffer = new ArrayBuffer(44 + data.length * 2);
  const view = new DataView(buffer);
  const writeStr = (o, s) => { for (let i = 0; i < s.length; i++) view.setUint8(o + i, s.charCodeAt(i)); };
  writeStr(0, 'RIFF'); view.setUint32(4, 36 + data.length * 2, true);
  writeStr(8, 'WAVE'); writeStr(12, 'fmt ');
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, targetRate, true); view.setUint32(28, targetRate * 2, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  writeStr(36, 'data'); view.setUint32(40, data.length * 2, true);
  let offset = 44;
  for (let i = 0; i < data.length; i++, offset += 2) {
    let s = Math.max(-1, Math.min(1, data[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
  }
  return new Blob([view], { type: 'audio/wav' });
}

async function flushSpeech(sr, forceBarge = false) {
  if (sending || speechChunks.length === 0) return;
  const toSend = speechChunks;
  speechChunks = [];
  inSpeech = false;
  sending = true;
  const wav = encodeWAV16k(toSend, sr);
  const barge = (forceBarge || document.getElementById('chkBargeIn').checked) ? '1' : '0';
  const eng = document.getElementById('asrMode').value;
  const minRms = parseFloat(document.getElementById('threshSlider').value || '0.20').toFixed(3);
  document.getElementById('status').textContent = `⏳ 降噪识别与推理中（${eng} → Qwen → TTS）...`;
  try {
    const resp = await fetch(`/api/audio_turn?barge_in=${barge}&engine=${encodeURIComponent(eng)}&min_rms=${encodeURIComponent(minRms)}`, { method: 'POST', headers: { 'Content-Type': 'audio/wav' }, body: wav });
    const data = await resp.json();
    if (!resp.ok || data.ok === false) {
      document.getElementById('status').textContent = '⚠️ ' + (data.detail || data.error || '未识别到有效语音');
    } else {
      document.getElementById('status').textContent = `🔊 机器人播报中：${data.user_text} → ${data.action}（ASR ${data.asr_sec||0}s / LLM ${data.llm_sec||0}s / TTS ${data.tts_sec||0}s）`;
      renderState(data.state);
    }
  } catch (err) {
    document.getElementById('status').textContent = '❌ 语音请求失败：' + err.message;
  } finally {
    sending = false;
  }
}

async function sendFastRecognizedText(txt) {
  if (!txt || sending) return;
  sending = true;
  document.getElementById('status').textContent = `⏳ 极速识别「${txt}」→ Qwen4 + TTS...`;
  try {
    const resp = await fetch('/api/text_turn', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text: txt }) });
    const data = await resp.json();
    if (!resp.ok || data.ok === false) {
      document.getElementById('status').textContent = '⚠️ ' + (data.detail || data.error || '请求失败');
    } else {
      document.getElementById('status').textContent = `🔊 机器人播报中：${data.user_text}（ASR ~0.2s / LLM ${data.llm_sec||0}s / 首句TTS ${data.tts_sec||0}s）`;
      renderState(data.state);
    }
  } catch (err) {
    document.getElementById('status').textContent = '❌ 请求异常：' + err.message;
  } finally {
    sending = false;
  }
}

async function startLive() {
  if (liveOn) return;
  const mode = document.getElementById('asrMode').value;
  if (mode === 'webspeech') {
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SR) {
      document.getElementById('status').textContent = '⚠️ 当前浏览器不支持 WebSpeech，已自动切换本地 MiniCPM-o';
      document.getElementById('asrMode').value = 'minicpm';
    } else {
      liveOn = true;
      speechRec = new SR();
      speechRec.lang = 'zh-CN';
      speechRec.continuous = true;
      speechRec.interimResults = true;
      speechRec.onresult = (ev) => {
        if (!liveOn) return;
        let interim = '', finalTxt = '';
        for (let i = ev.resultIndex; i < ev.results.length; i++) {
          const r = ev.results[i];
          if (r.isFinal) finalTxt += r[0].transcript;
          else interim += r[0].transcript;
        }
        const bargeIn = document.getElementById('chkBargeIn').checked;
        if (robotSpeaking && !bargeIn) {
          return;
        }
        if ((interim || finalTxt) && robotSpeaking && bargeIn) {
          fetch('/api/interrupt', { method: 'POST' }).catch(() => {});
        }
        if (interim) {
          document.getElementById('status').textContent = '🎙️ 实时听写中：' + interim;
        }
        if (finalTxt.trim()) {
          sendFastRecognizedText(finalTxt.trim());
        }
      };
      speechRec.onerror = (ev) => {
        if (ev.error === 'not-allowed') {
          document.getElementById('status').textContent = '❌ 麦克风权限被拒绝，请在浏览器地址栏允许麦克风';
          stopLive();
        }
      };
      speechRec.onend = () => {
        if (liveOn && speechRec) {
          try { speechRec.start(); } catch {}
        }
      };
      try {
        speechRec.start();
        document.getElementById('btnLive').classList.add('on');
        document.getElementById('btnLive').textContent = '⏹️ 关闭实时对话';
        document.getElementById('status').textContent = '⚡ 极速实时对话已开启（WebSpeech ~0.2s）！请直接说话...';
        return;
      } catch (err) {
        liveOn = false;
        document.getElementById('status').textContent = '❌ 启动极速语音失败：' + err.message;
        return;
      }
    }
  }
  try {
    // 若 PTT 热启动流正在占用麦克风，切入实时监听前先释放，避免 Windows USB 麦双开冲突
    if (pttWarmStream) {
      try { pttWarmStream.getTracks().forEach(t => t.stop()); } catch {}
      try { if (pttWarmCtx) pttWarmCtx.close(); } catch {}
      pttWarmStream = null; pttWarmCtx = null; pttWarmProc = null;
    }
    const devId = document.getElementById('micSelect').value;
    const audioConstraint = devId
      ? { deviceId: { exact: devId }, echoCancellation: true, noiseSuppression: true, autoGainControl: true }
      : { echoCancellation: true, noiseSuppression: true, autoGainControl: true };
    mediaStream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraint });
    await listMics();
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    if (audioCtx.state === 'suspended') await audioCtx.resume();
    const src = audioCtx.createMediaStreamSource(mediaStream);
    processor = audioCtx.createScriptProcessor(2048, 1, 1);
    preRoll = []; speechChunks = []; inSpeech = false;
    liveOn = true;

    processor.onaudioprocess = e => {
      if (!liveOn) return;
      const buf = new Float32Array(e.inputBuffer.getChannelData(0));
      let sum = 0;
      for (let i = 0; i < buf.length; i++) sum += buf[i] * buf[i];
      const rms = Math.sqrt(sum / buf.length);
      const baseThresh = parseFloat(document.getElementById('threshSlider').value);
      const bargeIn = document.getElementById('chkBargeIn').checked;
      // 机器人播报期间：开启打断时要求音量 >= 3.5x 阈值（区分贴近麦的人声与扬声器回声），未开启则硬静音
      const effThresh = robotSpeaking ? (bargeIn ? Math.max(0.045, baseThresh * 3.5) : 99.0) : baseThresh;

      const pct = Math.min(100, Math.round((rms / 0.50) * 100));
      const fill = document.getElementById('meterFill');
      fill.style.width = pct + '%';
      fill.className = 'meter-fill' + (rms >= effThresh ? ' hot' : '');
      document.getElementById('rmsVal').textContent = rms.toFixed(3);

      const now = performance.now();
      // 机器人播报中或播报结束后 1.4s 冷却期内，若未开启打断则硬静音丢弃音频，杜绝自言自语！
      if (!bargeIn && (robotSpeaking || now < micMuteUntilMs)) {
        inSpeech = false;
        speechChunks = [];
        preRoll = [];
        return;
      }
      if (sending) return;
      preRoll.push(buf);
      if (preRoll.length > 12) preRoll.shift();

      if (rms >= effThresh) {
        if (!inSpeech) {
          inSpeech = true;
          speechStartMs = now;
          speechChunks = preRoll.slice();
          document.getElementById('status').textContent = '🎙️ 检测到人声，正在实时采集...';
          if (robotSpeaking && bargeIn) {
            fetch('/api/interrupt', { method: 'POST' }).catch(() => {});
          }
        } else {
          speechChunks.push(buf);
        }
        lastVoiceMs = now;
        if (now - speechStartMs > 12000) {
          flushSpeech(audioCtx.sampleRate);
        }
      } else if (inSpeech) {
        speechChunks.push(buf);
        if (now - lastVoiceMs > 1100) {
          if (now - speechStartMs >= 350) {
            flushSpeech(audioCtx.sampleRate);
          } else {
            inSpeech = false;
            speechChunks = [];
            document.getElementById('status').textContent = '👂 实时监听中，请直接说话...';
          }
        }
      }
    };

    src.connect(processor);
    processor.connect(audioCtx.destination);
    document.getElementById('btnLive').classList.add('on');
    document.getElementById('btnLive').textContent = '⏹️ 关闭实时对话';
    document.getElementById('status').textContent = '👂 实时监听已开启！请直接对电脑说话（观察上方音量条）...';
  } catch (err) {
    document.getElementById('status').textContent = '❌ 无法打开电脑麦克风：' + err.message;
  }
}

function stopLive() {
  liveOn = false; inSpeech = false; speechChunks = [];
  if (speechRec) { try { speechRec.onend = null; speechRec.stop(); } catch {} speechRec = null; }
  if (processor) { try { processor.disconnect(); } catch {} processor = null; }
  if (mediaStream) { mediaStream.getTracks().forEach(t => t.stop()); mediaStream = null; }
  if (audioCtx) { try { audioCtx.close(); } catch {} audioCtx = null; }
  document.getElementById('btnLive').classList.remove('on');
  document.getElementById('btnLive').textContent = '🎙️ 开启实时对话（免按键）';
  document.getElementById('meterFill').style.width = '0%';
  document.getElementById('status').textContent = '已停止实时监听。';
}

async function sendText() {
  const el = document.getElementById('txtInput');
  const txt = el.value.trim();
  if (!txt) return;
  el.value = '';
  document.getElementById('status').textContent = '⏳ 正在推理并推送机器人扬声器...';
  try {
    const resp = await fetch('/api/text_turn', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text: txt }) });
    const data = await resp.json();
    if (!resp.ok || data.ok === false) {
      document.getElementById('status').textContent = '⚠️ ' + (data.detail || data.error || '请求失败');
    } else {
      document.getElementById('status').textContent = `🔊 机器人播报中（LLM ${data.llm_sec||0}s / TTS ${data.tts_sec||0}s）`;
      renderState(data.state);
    }
  } catch (err) {
    document.getElementById('status').textContent = '❌ 请求异常：' + err.message;
  }
}

function renderState(s) {
  const wasSpeaking = robotSpeaking;
  robotSpeaking = !!s.speaking;
  if (wasSpeaking && !robotSpeaking) {
    micMuteUntilMs = performance.now() + 550;
  }
  const itemsStr = (s.items && s.items.length)
    ? s.items.map(x => `${x.toy_tag} × ${x.quantity}`).join('、')
    : '（空）';
  const modeMap = { FREE: '自由互动(FREE)', ORDERING: '功能点单(ORDERING)', WAITING_LOCK: '等待锁单', EXECUTING: '单向执行播报', ENDING_PLAYBACK: '结束语播报中' };
  document.getElementById('draftBox').innerHTML =
    `语音模式：<b>${modeMap[s.mode] || s.mode}</b> ｜ 草稿版本：<b>rev=${s.revision}</b> ｜ 清单：<b>${itemsStr}</b> ｜ 待补数量：<b>${s.pending_qty || 0}</b> ｜ 复述播完可确认：<b>${s.confirmation_ready ? '✅ 是' : '⏳ 否'}</b> ｜ 锁单：<b>${s.locked_order_id || '未锁单'}</b> ｜ 扬声器：<b>${s.speaking ? '🔊 播报中' : '空闲'}</b>`;
  const log = document.getElementById('logBox');
  log.innerHTML = (s.history || []).slice().reverse().map(h => `
    <div class="msg">
      <div class="u">👤 [${h.source}] #${h.turn_id}: ${h.user}</div>
      <div class="a">🤖 小盖 (${h.action}${h.robot_action ? ' · 动作:' + h.robot_action : ''}): ${h.reply}</div>
      <div class="meta">LLM ${h.llm_sec}s · TTS ${h.tts_sec}s · 机器人播报: ${h.playback}</div>
    </div>
  `).join('');
}

async function refreshHealth() {
  try {
    const h = await (await fetch('/api/health')).json();
    const s = h.services || {};
    const m = h.motion || {};
    const mLabel = m.active ? '运行中(锁腿高)' : (m.starting || m.running ? '启动中(~25s)' : '已停止');
    const mCls = m.active ? 'ok' : (m.starting || m.running ? 'badge' : 'warn');
    document.getElementById('badges').innerHTML = [
      `<span class="badge ${s.asr?'ok':'warn'}">智元 ASR (SenseVoice/Paraformer): ${s.asr?'在线':'离线'}</span>`,
      `<span class="badge ${s.qwen4?'ok':'warn'}">智元 LLM 代理 (vLLM 14B): ${s.qwen4?'在线':'离线'}</span>`,
      `<span class="badge ${s.tts?'ok':'warn'}">智元 CosyVoice-300M-SFT: ${s.tts?'在线':'离线'}</span>`,
      `<span class="badge ${mCls}">上身动作: ${mLabel}</span>`,
      `<span class="badge ${s.halo?'ok':'badge'}">HALO Mock (8765): ${s.halo?'已连接':'独立预览'}</span>`,
      `<span class="badge ok">机器人扬声器: ${h.robot}</span>`,
    ].join('');
  } catch {}
}

async function pollState() {
  try { renderState(await (await fetch('/api/state')).json()); } catch {}
}

document.getElementById('btnLive').onclick = () => liveOn ? stopLive() : startLive();

// 按住说话（常驻预热麦克风 + 450ms 前置缓存 + 250ms 尾音缓冲）：0ms 启动延迟，绝不吞开头、绝不切结尾！
let pttActive = false, pttWarmCtx = null, pttWarmStream = null, pttWarmProc = null;
let pttPreRoll = [], pttChunks = [], pttStopTimer = null;

async function ensurePttMicWarm() {
  if (pttWarmCtx && pttWarmStream && pttWarmProc) {
    if (pttWarmCtx.state === 'suspended') await pttWarmCtx.resume();
    return true;
  }
  const devId = document.getElementById('micSelect').value;
  const audioConstraint = devId
    ? { deviceId: { exact: devId }, echoCancellation: true, noiseSuppression: true, autoGainControl: true }
    : { echoCancellation: true, noiseSuppression: true, autoGainControl: true };
  pttWarmStream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraint });
  await listMics().then(async () => {
  try {
    await ensurePttMicWarm();
    const st = document.getElementById('status');
    if (st && !st.textContent.includes('录音')) {
      st.textContent = '🟢 麦克风已热启动就绪（430ms前置缓冲）— 按住空格键或按钮即可零延迟说话';
    }
  } catch (e) {
    // 浏览器若要求首次用户交互才允许 AudioContext，点击/按键瞬间自动热启动
    const _unlock = async () => {
      window.removeEventListener('pointerdown', _unlock);
      try {
        await ensurePttMicWarm();
        document.getElementById('status').textContent = '🟢 麦克风已热启动就绪（430ms前置缓冲）— 按住空格键或按钮即可零延迟说话';
      } catch {}
    };
    window.addEventListener('pointerdown', _unlock, { once: true });
  }
});
  pttWarmCtx = new (window.AudioContext || window.webkitAudioContext)();
  if (pttWarmCtx.state === 'suspended') await pttWarmCtx.resume();
  const src = pttWarmCtx.createMediaStreamSource(pttWarmStream);
  pttWarmProc = pttWarmCtx.createScriptProcessor(2048, 1, 1);
  pttPreRoll = [];
  pttWarmProc.onaudioprocess = e => {
    const buf = new Float32Array(e.inputBuffer.getChannelData(0));
    let sum = 0;
    for (let i = 0; i < buf.length; i++) sum += buf[i] * buf[i];
    const rms = Math.sqrt(sum / buf.length);
    if (!liveOn) {
      document.getElementById('meterFill').style.width = Math.min(100, Math.round((rms / 0.50) * 100)) + '%';
      document.getElementById('rmsVal').textContent = rms.toFixed(3);
    }
    pttPreRoll.push(buf);
    if (pttPreRoll.length > 14) pttPreRoll.shift(); // ~600ms 持续前置缓存
    if (pttActive) pttChunks.push(buf);
  };
  src.connect(pttWarmProc);
  pttWarmProc.connect(pttWarmCtx.destination);
  return true;
}

async function startPtt() {
  if (pttActive || sending) return;
  if (pttStopTimer) { clearTimeout(pttStopTimer); pttStopTimer = null; }
  if (liveOn) stopLive();
  // 按下说话瞬间立刻让机器人闭嘴（毫秒级打断），确保清晰听取用户完整表达！
  fetch('/api/interrupt', { method: 'POST' }).catch(() => {});
  robotSpeaking = false;
  micMuteUntilMs = 0;
  try {
    await ensurePttMicWarm();
    pttChunks = pttPreRoll.slice(-10); // 自动带入按下前 ~430ms，绝不吞开头第一两个字！
    pttActive = true;
    const btn = document.getElementById('btnPtt');
    btn.style.background = '#dc2626';
    btn.textContent = '🔴 正在录音... 松开发送';
    document.getElementById('status').textContent = '🎙️ 按住说话中，请说完后松开按钮/空格键...';
  } catch (err) {
    pttActive = false;
    document.getElementById('status').textContent = '❌ 无法打开麦克风：' + err.message;
  }
}

function stopPtt() {
  if (!pttActive) return;
  const btn = document.getElementById('btnPtt');
  btn.style.background = '#2563eb';
  btn.textContent = '🎤 按住说话（或按住空格键 · 零误触发）';
  // 松开后额外保留 250ms 尾音缓冲，避免松手太快切掉最后一个字
  pttStopTimer = setTimeout(async () => {
    pttStopTimer = null;
    pttActive = false;
    const sr = pttWarmCtx ? pttWarmCtx.sampleRate : 48000;
    const chunks = pttChunks;
    pttChunks = [];
    if (chunks.length < 4) {
      document.getElementById('status').textContent = '⚠️ 按住时间太短，请按住说完再松开。';
      return;
    }
    speechChunks = chunks;
    await flushSpeech(sr, true);
  }, 250);
}
const btnPtt = document.getElementById('btnPtt');
btnPtt.onmousedown = e => { e.preventDefault(); startPtt(); };
btnPtt.onmouseup = () => stopPtt();
btnPtt.onmouseleave = () => { if (pttActive) stopPtt(); };
btnPtt.ontouchstart = e => { e.preventDefault(); startPtt(); };
btnPtt.ontouchend = () => stopPtt();
window.addEventListener('keydown', e => {
  if (e.code === 'Space' && !e.repeat && document.activeElement.tagName !== 'INPUT') {
    e.preventDefault();
    startPtt();
  }
});
window.addEventListener('keyup', e => {
  if (e.code === 'Space' && pttActive) {
    e.preventDefault();
    stopPtt();
  }
});
document.getElementById('threshSlider').oninput = e => { document.getElementById('threshVal').textContent = e.target.value; };
document.getElementById('volSlider').oninput = e => {
  document.getElementById('volVal').textContent = e.target.value + 'x';
  fetch('/api/volume', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ scale: parseFloat(e.target.value) }) }).catch(() => {});
};
document.getElementById('micSelect').onchange = async () => {
  if (liveOn) { stopLive(); startLive(); }
  if (pttWarmStream) {
    try { pttWarmStream.getTracks().forEach(t => t.stop()); } catch {}
    try { if (pttWarmCtx) pttWarmCtx.close(); } catch {}
    pttWarmStream = null; pttWarmCtx = null; pttWarmProc = null;
  }
  try { await ensurePttMicWarm(); } catch {}
};
document.getElementById('asrMode').onchange = () => { if (liveOn) { stopLive(); startLive(); } };
document.getElementById('btnSend').onclick = sendText;
document.getElementById('txtInput').onkeydown = e => { if (e.key === 'Enter') sendText(); };
document.getElementById('btnStop').onclick = async () => {
  const d = await (await fetch('/api/interrupt', { method: 'POST' })).json();
  document.getElementById('status').textContent = '⏹️ 已打断机器人扬声器播报（未播完确认凭据已作废）';
  renderState(d.state);
};
document.getElementById('btnReset').onclick = async () => {
  const d = await (await fetch('/api/reset', { method: 'POST' })).json();
  document.getElementById('status').textContent = '🔄 已新建会话（自由互动模式）';
  renderState(d.state);
};
document.getElementById('btnGreet').onclick = async () => {
  const d = await (await fetch('/api/greeting/p00', { method: 'POST' })).json();
  document.getElementById('status').textContent = d.ok ? ('👋 P00 迎宾播报中：' + d.reply) : ('⚠️ ' + d.error);
  if (d.state) renderState(d.state);
};
document.getElementById('btnDemoEnd').onclick = async () => {
  const d = await (await fetch('/api/demo/delivery_voice', { method: 'POST' })).json();
  document.getElementById('status').textContent = '🧪 ' + (d.message || '已触发交付播报');
  if (d.state) renderState(d.state);
};
document.getElementById('chkAutoExec').onchange = e => {
  fetch('/api/auto_exec', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ enabled: e.target.checked }) }).catch(() => {});
};
document.getElementById('btnMotionStart').onclick = async () => {
  const d = await (await fetch('/api/motion/start', { method: 'POST' })).json();
  document.getElementById('status').textContent = '🤖 ' + (d.message || '正在启动上身动作...');
  setTimeout(refreshHealth, 2000);
};
document.getElementById('btnMotionStop').onclick = async () => {
  const d = await (await fetch('/api/motion/stop', { method: 'POST' })).json();
  document.getElementById('status').textContent = '🛑 ' + (d.message || '已停止上身动作');
  setTimeout(refreshHealth, 1500);
};
async function launchPipeline(doll, label) {
  const resp = await fetch('/api/pipeline/start', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ doll }) });
  const d = await resp.json();
  document.getElementById('status').textContent = resp.ok ? `🚀 已启动「${label}」全流程窗口（将自动停上身动作→复位→B到A→抓取→A到B→左臂交付→恢复上身动作）` : ('❌ ' + (d.detail || '启动失败'));
}
document.getElementById('btnPipeCow').onclick = () => launchPipeline('cow', '蓝色小牛');
document.getElementById('btnPipeChick').onclick = () => launchPipeline('chick', '黄色小鸡');
document.getElementById('btnPipeTiger').onclick = () => launchPipeline('tiger', '红色小老虎');

listMics().then(async () => {
  try {
    await ensurePttMicWarm();
    const st = document.getElementById('status');
    if (st && !st.textContent.includes('录音')) {
      st.textContent = '🟢 麦克风已热启动就绪（430ms前置缓冲）— 按住空格键或按钮即可零延迟说话';
    }
  } catch (e) {
    // 浏览器若要求首次用户交互才允许 AudioContext，点击/按键瞬间自动热启动
    const _unlock = async () => {
      window.removeEventListener('pointerdown', _unlock);
      try {
        await ensurePttMicWarm();
        document.getElementById('status').textContent = '🟢 麦克风已热启动就绪（430ms前置缓冲）— 按住空格键或按钮即可零延迟说话';
      } catch {}
    };
    window.addEventListener('pointerdown', _unlock, { once: true });
  }
});
refreshHealth();
pollState();
setInterval(pollState, 1200);
setInterval(refreshHealth, 8000);
</script>
</body>
</html>
"""


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8788, log_level="info")
