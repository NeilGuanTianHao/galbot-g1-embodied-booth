import { useEffect, useRef, useState } from "react";
import "./video.css";
const names = ["头部 · HEAD", "左腕 · LEFT WRIST", "右腕 · RIGHT WRIST"];
const states: Record<string, string> = {
  connecting: "正在连接相机 · CONNECTING",
  priority: "观测通道使用中 · PAUSED",
  retry: "相机未就绪 · RETRYING",
  offline: "视频隧道离线 · RECONNECTING",
  stale: "画面过期 · STALE",
  waiting: "等待视频 · WAITING",
  paused: "已暂停 · PAUSED",
};
export function G1Video({
  remote,
  publish,
}: {
  remote?: string;
  publish?: (i: number) => void;
}) {
  useEffect(() => {
    select(["stereo", "left_arm", "right_arm"].indexOf(remote || ""));
  }, [remote]);
  function pick(i: number) {
    select(i);
    publish?.(i);
  }
  const [active, toggle] = useState(true),
    [focus, select] = useState(-1),
    [state, setState] = useState("connecting"),
    [metrics, update] = useState("");
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const wrap = ref.current!;
    const views = Array.from(wrap.querySelectorAll("canvas"));
    let alive = true,
      ws: WebSocket | undefined,
      retry = 0,
      request = 0,
      last = 0,
      start = 0,
      count = 0,
      sent = 0,
      fps = 0;
    function clear(next: string) {
      for (const v of views) v.getContext("2d")!.clearRect(0, 0, 640, 480);
      setState(next);
      update("");
      last = count = start = 0;
    }
    function connect() {
      if (!alive || !active || document.hidden) return;
      clear("connecting");
      const proto = location.protocol === "https:" ? "wss:" : "ws:";
      const sock = new WebSocket(`${proto}//${location.host}/ws/v1/g1video`);
      ws = sock;
      sock.binaryType = "arraybuffer";
      function pull() {
        if (alive && sock === ws && sock.readyState === 1) {
          sent = performance.now();
          sock.send("next");
        }
      }
      sock.onopen = pull;
      sock.onmessage = async (e) => {
        if (!alive || sock !== ws) return;
        if (typeof e.data === "string") {
          if (e.data !== "wait") clear(e.data);
          request = window.setTimeout(pull, e.data === "wait" ? 20 : 200);
          return;
        }
        try {
          const header = new DataView(e.data);
          const skew = header.getFloat32(4);
          const img = await createImageBitmap(
            new Blob([e.data.slice(8)], { type: "image/jpeg" }),
          );
          try {
            if (!alive || ws !== sock) return;
            const now = performance.now();
            if (
              now - sent > 700 ||
              !(skew >= 0 && skew <= 20) ||
              img.width !== 1920 ||
              img.height !== 480
            ) {
              clear("stale");
              return;
            }
            views.forEach((v, i) =>
              v
                .getContext("2d")!
                .drawImage(img, i * 640, 0, 640, 480, 0, 0, 640, 480),
            );
            last = now;
            count++;
            if (!start) start = now;
            if (now - start >= 1000) {
              fps = Math.round((count * 10000) / (now - start)) / 10;
              count = 0;
              start = now;
            }
            setState("live");
            update(
              (fps ? fps + " FPS · " : "") +
                "Δ " +
                skew.toFixed(1) +
                " ms · #" +
                header.getUint32(0),
            );
          } finally {
            img.close();
          }
        } catch {
          clear("stale");
        } finally {
          pull();
        }
      };
      sock.onclose = () => {
        if (alive && sock === ws) {
          clear("offline");
          retry = window.setTimeout(connect, 2200);
        }
      };
    }
    function close() {
      clearTimeout(retry);
      clearTimeout(request);
      const old = ws;
      ws = undefined;
      old?.close();
    }
    function visibility() {
      close();
      clear("paused");
      connect();
    }
    visibility();
    const timer = setInterval(() => {
      if (last && performance.now() - last > 900) clear("stale");
      if (ws?.readyState === 1 && performance.now() - sent > 3500) ws.close();
    }, 200);
    document.addEventListener("visibilitychange", visibility);
    return () => {
      alive = false;
      close();
      clearInterval(timer);
      document.removeEventListener("visibilitychange", visibility);
    };
  }, [active]);
  return (
    <div className="g1stream" ref={ref}>
      <div className="videobar">
        <strong>{"G1　/　640 × 480"}</strong>
        <span className={state === "live" ? "onair" : ""}>
          {state === "live" ? "● LIVE　" + metrics : states[state]}
        </span>
        <button onClick={() => pick(-1)} disabled={focus === -1}>
          {"三路同屏 · ALL"}
        </button>
        <button onClick={() => toggle(!active)}>
          {active ? "暂停 · Pause" : "连接 · Start"}
        </button>
        <button
          onClick={() =>
            document.fullscreenElement
              ? document.exitFullscreen()
              : ref.current?.requestFullscreen()
          }
        >
          {"全屏 · Fullscreen"}
        </button>
      </div>
      <div className="g1grid">
        {names.map((n, i) => (
          <button
            key={n}
            hidden={focus !== -1 && i !== focus}
            onClick={() => pick(focus === i ? -1 : i)}
          >
            <canvas width="640" height="480" />
            <span>{n}</span>
            {state !== "live" && <em>{states[state]}</em>}
          </button>
        ))}
      </div>
    </div>
  );
}
