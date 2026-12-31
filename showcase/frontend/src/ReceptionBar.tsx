import { useEffect, useRef, useState } from "react";
import { Mic, MicOff, Sparkles, Square } from "lucide-react";

const MIC_STORAGE_KEY = "galbot.operator.micChoice";
const THRESH_STORAGE_KEY = "galbot.operator.minRms";
const DEFAULT_NOISE_THRESH = 0.24;
const METER_MAX_RMS = 0.55;

type MicDevice = {
  deviceId: string;
  label: string;
};

type RemoteMicDevice = {
  device: string;
  label: string;
  is_usb?: boolean;
};

function encodeWAV16k(chunks: Float32Array[], srcRate: number): Blob {
  let totalLen = 0;
  for (const c of chunks) totalLen += c.length;
  const merged = new Float32Array(totalLen);
  let off = 0;
  for (const c of chunks) {
    merged.set(c, off);
    off += c.length;
  }
  const targetRate = 16000;
  let data: Float32Array;
  if (srcRate === targetRate) {
    data = merged;
  } else {
    const ratio = srcRate / targetRate;
    const outLen = Math.max(1, Math.round(merged.length / ratio));
    data = new Float32Array(outLen);
    for (let i = 0; i < outLen; i++) {
      const idx = i * ratio;
      const i0 = Math.floor(idx);
      const i1 = Math.min(merged.length - 1, i0 + 1);
      const frac = idx - i0;
      data[i] = merged[i0] * (1 - frac) + merged[i1] * frac;
    }
  }
  const buffer = new ArrayBuffer(44 + data.length * 2);
  const view = new DataView(buffer);
  const writeStr = (o: number, s: string) => {
    for (let i = 0; i < s.length; i++) view.setUint8(o + i, s.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + data.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, targetRate, true);
  view.setUint32(28, targetRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, data.length * 2, true);
  let p = 44;
  for (let i = 0; i < data.length; i++, p += 2) {
    const s = Math.max(-1, Math.min(1, data[i]));
    view.setInt16(p, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([view], { type: "audio/wav" });
}

export function ReceptionBar() {
  const [localMics, setLocalMics] = useState<MicDevice[]>([]);
  const [remoteMics, setRemoteMics] = useState<RemoteMicDevice[]>([]);
  // Value format: "remote:auto" | "remote:plughw:2,0" | "local:" | "local:<deviceId>"
  const [micChoice, setMicChoice] = useState<string>(
    () => localStorage.getItem(MIC_STORAGE_KEY) || "remote:auto",
  );
  const [minRms, setMinRms] = useState<number>(() => {
    const saved = Number(localStorage.getItem(THRESH_STORAGE_KEY));
    return Number.isFinite(saved) && saved >= 0.05 && saved <= 0.6
      ? saved
      : DEFAULT_NOISE_THRESH;
  });
  const [active, setActive] = useState(false);
  const [busy, setBusy] = useState(false);
  const [statusText, setStatusText] = useState("待机");
  const [levelPct, setLevelPct] = useState(0);

  const minRmsRef = useRef(minRms);
  minRmsRef.current = minRms;
  const liveRef = useRef(false);
  const sendingRef = useRef(false);
  const robotSpeakingRef = useRef(false);
  const micMuteUntilRef = useRef(0);
  const streamRef = useRef<MediaStream | null>(null);
  const ctxRef = useRef<AudioContext | null>(null);
  const procRef = useRef<ScriptProcessorNode | null>(null);
  const preRollRef = useRef<Float32Array[]>([]);
  const speechChunksRef = useRef<Float32Array[]>([]);
  const inSpeechRef = useRef(false);
  const speechStartRef = useRef(0);
  const lastVoiceRef = useRef(0);

  const isRemoteChoice = (val: string) => val.startsWith("remote:");
  const parseRemoteDev = (val: string) => val.slice("remote:".length) || "auto";
  const parseLocalId = (val: string) =>
    val.startsWith("local:") ? val.slice("local:".length) : "";

  const refreshMics = async () => {
    try {
      const r = await fetch("/api/v1/reception/remote_mics");
      if (r.ok) {
        const d = await r.json();
        const devs: RemoteMicDevice[] = Array.isArray(d.devices)
          ? d.devices
          : [];
        setRemoteMics(devs);
        // If user has no saved choice and no remote mic exists, fall back to local default
        if (!localStorage.getItem(MIC_STORAGE_KEY) && devs.length === 0) {
          setMicChoice("local:");
        }
      }
    } catch {
      // ignore
    }
    if (!navigator.mediaDevices?.enumerateDevices) return;
    try {
      const devs = await navigator.mediaDevices.enumerateDevices();
      const inputs = devs
        .filter((d) => d.kind === "audioinput")
        .map((d, i) => ({
          deviceId: d.deviceId,
          label: d.label || `本机麦克风 #${i + 1}`,
        }));
      setLocalMics(inputs);
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    refreshMics();
    // Sync initial state if remote 37 mic is already running on backend
    fetch("/api/v1/reception/status")
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d && typeof d.min_rms === "number" && !localStorage.getItem(THRESH_STORAGE_KEY)) {
          setMinRms(d.min_rms);
        }
        if (d && d.remote_mic_active) {
          setActive(true);
          setStatusText(d.remote_mic_status || "37无线麦监听中");
        }
      })
      .catch(() => {});
    const md = navigator.mediaDevices;
    if (md && "addEventListener" in md) {
      md.addEventListener("devicechange", refreshMics);
      return () => md.removeEventListener("devicechange", refreshMics);
    }
  }, []);

  // Poll status while active (syncs robotSpeaking + remote 37 mic RMS/status)
  useEffect(() => {
    if (!active) return;
    let alive = true;
    const remoteMode = isRemoteChoice(micChoice);
    const poll = async () => {
      try {
        const res = await fetch("/api/v1/reception/status");
        if (!res.ok || !alive) return;
        const data = await res.json();
        const prev = robotSpeakingRef.current;
        const nowSpeak = Boolean(data.robot_speaking);
        robotSpeakingRef.current = nowSpeak;
        if (prev && !nowSpeak) {
          micMuteUntilRef.current = performance.now() + 300;
        }
        if (remoteMode) {
          const rrms = Number(data.remote_mic_rms || 0);
          setLevelPct(Math.min(100, Math.round((rrms / METER_MAX_RMS) * 100)));
          if (data.remote_mic_status) {
            setStatusText(String(data.remote_mic_status));
          }
        }
      } catch {
        // ignore
      }
    };
    poll();
    const timer = window.setInterval(poll, remoteMode ? 350 : 1200);
    return () => {
      alive = false;
      window.clearInterval(timer);
    };
  }, [active, micChoice]);

  const stopLocalMicStream = () => {
    liveRef.current = false;
    inSpeechRef.current = false;
    speechChunksRef.current = [];
    preRollRef.current = [];
    if (procRef.current) {
      try {
        procRef.current.disconnect();
      } catch {
        // ignore
      }
      procRef.current = null;
    }
    if (streamRef.current) {
      try {
        streamRef.current.getTracks().forEach((t) => t.stop());
      } catch {
        // ignore
      }
      streamRef.current = null;
    }
    if (ctxRef.current) {
      try {
        ctxRef.current.close();
      } catch {
        // ignore
      }
      ctxRef.current = null;
    }
    setLevelPct(0);
  };

  useEffect(() => {
    return () => stopLocalMicStream();
  }, []);

  const flushSpeech = async (sr: number) => {
    if (sendingRef.current || speechChunksRef.current.length === 0) return;
    const toSend = speechChunksRef.current;
    speechChunksRef.current = [];
    inSpeechRef.current = false;
    sendingRef.current = true;
    setStatusText("识别推理中...");
    try {
      const wav = encodeWAV16k(toSend, sr);
      const url = `/api/v1/reception/audio_turn?barge_in=1&engine=sensevoice&min_rms=${minRmsRef.current.toFixed(3)}`;
      const resp = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "audio/wav" },
        body: wav,
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok || data.ok === false) {
        setStatusText("监听中");
      } else {
        setStatusText(
          data.action === "order_locked_live" ||
            data.action === "order_locked_live_basket"
            ? "已锁单执行中"
            : "播报中 · 监听中",
        );
      }
    } catch {
      setStatusText("语音请求重试中");
    } finally {
      sendingRef.current = false;
    }
  };

  const startLocalMicStream = async (targetMicId: string) => {
    stopLocalMicStream();
    const audioConstraint: MediaTrackConstraints = targetMicId
      ? {
          deviceId: { exact: targetMicId },
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        }
      : {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        };
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: audioConstraint,
    });
    streamRef.current = stream;
    await refreshMics();

    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext: typeof AudioContext })
        .webkitAudioContext;
    const audioCtx = new AudioCtx();
    if (audioCtx.state === "suspended") await audioCtx.resume();
    ctxRef.current = audioCtx;

    const src = audioCtx.createMediaStreamSource(stream);
    const proc = audioCtx.createScriptProcessor(2048, 1, 1);
    procRef.current = proc;
    liveRef.current = true;

    proc.onaudioprocess = (e) => {
      if (!liveRef.current) return;
      const buf = new Float32Array(e.inputBuffer.getChannelData(0));
      let sum = 0;
      for (let i = 0; i < buf.length; i++) sum += buf[i] * buf[i];
      const rms = Math.sqrt(sum / buf.length);
      const baseThresh = minRmsRef.current;
      const bargeThresh = Math.max(0.36, baseThresh * 1.8);
      const effThresh = robotSpeakingRef.current ? bargeThresh : baseThresh;

      setLevelPct(Math.min(100, Math.round((rms / METER_MAX_RMS) * 100)));

      const now = performance.now();
      if (sendingRef.current) return;
      if (now < micMuteUntilRef.current && rms < bargeThresh) {
        return;
      }

      preRollRef.current.push(buf);
      if (preRollRef.current.length > 12) preRollRef.current.shift();

      if (rms >= effThresh) {
        if (!inSpeechRef.current) {
          inSpeechRef.current = true;
          speechStartRef.current = now;
          speechChunksRef.current = preRollRef.current.slice();
          setStatusText("采集人声...");
        } else {
          speechChunksRef.current.push(buf);
        }
        lastVoiceRef.current = now;
        if (now - speechStartRef.current > 12000) {
          flushSpeech(audioCtx.sampleRate);
        }
      } else if (inSpeechRef.current) {
        speechChunksRef.current.push(buf);
        if (now - lastVoiceRef.current > 550) {
          if (now - speechStartRef.current >= 140) {
            flushSpeech(audioCtx.sampleRate);
          } else {
            inSpeechRef.current = false;
            speechChunksRef.current = [];
            setStatusText("监听中");
          }
        }
      }
    };

    src.connect(proc);
    proc.connect(audioCtx.destination);
  };

  const handleToggleReception = async () => {
    if (busy) return;
    setBusy(true);
    try {
      if (!active) {
        const useRemote = isRemoteChoice(micChoice);
        setStatusText(useRemote ? "连接37麦启动中..." : "启动迎宾中...");
        const res = await fetch("/api/v1/reception/start", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            mic_source: useRemote ? "remote_37" : "local",
            remote_device: useRemote ? parseRemoteDev(micChoice) : "auto",
            min_rms: minRmsRef.current,
          }),
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          throw new Error(data.detail || "启动迎宾服务失败");
        }
        if (!useRemote) {
          await startLocalMicStream(parseLocalId(micChoice));
        } else {
          stopLocalMicStream();
        }
        setActive(true);
        setStatusText(useRemote ? "37无线麦监听中" : "本机麦监听中");
      } else {
        stopLocalMicStream();
        setActive(false);
        setStatusText("正在停止...");
        await fetch("/api/v1/reception/stop", { method: "POST" }).catch(
          () => {},
        );
        setStatusText("待机");
      }
    } catch (err) {
      stopLocalMicStream();
      setActive(false);
      setStatusText(
        "失败: " + (err instanceof Error ? err.message : String(err)),
      );
    } finally {
      setBusy(false);
    }
  };

  const handleMicChange = async (newChoice: string) => {
    setMicChoice(newChoice);
    localStorage.setItem(MIC_STORAGE_KEY, newChoice);
    if (!active) return;
    const useRemote = isRemoteChoice(newChoice);
    setStatusText("切换麦克风...");
    try {
      if (useRemote) {
        stopLocalMicStream();
        await fetch("/api/v1/reception/mic_switch", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            mic_source: "remote_37",
            remote_device: parseRemoteDev(newChoice),
            min_rms: minRmsRef.current,
          }),
        });
        setStatusText("37无线麦监听中");
      } else {
        await fetch("/api/v1/reception/mic_switch", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ mic_source: "local" }),
        });
        await startLocalMicStream(parseLocalId(newChoice));
        setStatusText("本机麦监听中");
      }
    } catch (err) {
      setStatusText(
        "切麦失败: " + (err instanceof Error ? err.message : String(err)),
      );
    }
  };

  const handleThresholdChange = (rawVal: string) => {
    const val = Math.max(0.06, Math.min(0.55, Number(rawVal) || DEFAULT_NOISE_THRESH));
    setMinRms(val);
    minRmsRef.current = val;
    localStorage.setItem(THRESH_STORAGE_KEY, val.toFixed(2));
    fetch("/api/v1/reception/threshold", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ min_rms: val }),
    }).catch(() => {});
  };

  const threshPct = Math.min(100, Math.round((minRms / METER_MAX_RMS) * 100));

  return (
    <div className="reception-bar" title={`迎宾语音状态：${statusText}`}>
      <div className="reception-mic-wrap">
        {active ? <Mic size={15} className="mic-on" /> : <MicOff size={15} />}
        <select
          className="reception-mic-select"
          value={micChoice}
          aria-label="输入麦克风"
          onChange={(e) => handleMicChange(e.target.value)}
        >
          <optgroup label="37服务器无线麦（换电脑免插拔·推荐）">
            <option value="remote:auto">
              🌐 [37自动]{remoteMics[0] ? ` ${remoteMics[0].label}` : " USB无线麦"}
            </option>
            {remoteMics.map((rm) => (
              <option key={rm.device} value={`remote:${rm.device}`}>
                🌐 [37] {rm.label} ({rm.device})
              </option>
            ))}
          </optgroup>
          <optgroup label="当前电脑本地麦克风">
            <option value="local:">💻 本机默认麦克风</option>
            {localMics.map((m) => (
              <option key={m.deviceId} value={`local:${m.deviceId}`}>
                💻 {m.label}
              </option>
            ))}
          </optgroup>
        </select>
      </div>
      <div
        className="reception-thresh"
        title="降噪门限（触发阈值）：向右调高可屏蔽展台环境噪音，红线为当前触发门限"
      >
        <span className="reception-thresh-label">
          降噪 <b>{minRms.toFixed(2)}</b>
        </span>
        <input
          type="range"
          min="0.06"
          max="0.55"
          step="0.02"
          value={minRms}
          aria-label="降噪门限"
          onChange={(e) => handleThresholdChange(e.target.value)}
        />
      </div>
      <button
        type="button"
        className={active ? "reception-btn active" : "reception-btn"}
        disabled={busy}
        onClick={handleToggleReception}
      >
        {active ? <Square size={14} /> : <Sparkles size={15} />}
        <span>{busy ? "处理中..." : active ? "停止迎宾" : "一键启动迎宾"}</span>
      </button>
      <div className="reception-meta">
        <span className={active ? "reception-status on" : "reception-status"}>
          {statusText}
        </span>
        {active && (
          <div className="reception-meter" title={`实时音量 vs 门限 ${minRms.toFixed(2)}`}>
            <i style={{ width: `${levelPct}%` }} />
            <span className="reception-meter-mark" style={{ left: `${threshPct}%` }} />
          </div>
        )}
      </div>
    </div>
  );
}
