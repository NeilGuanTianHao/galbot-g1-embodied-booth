import { useI18n } from "./i18n";
import { useEffect, useRef, useState } from "react";

import { G1Video } from "./G1Video";
import { ReceptionBar } from "./ReceptionBar";
type Check = {
  id: string;
  toy: string;
  skill: string;
  source: string;
  ms?: number;
  vision?: string;
  grip_out?: number;
  step?: number;
  frames?: number;
};
export type Turn = {
  created?: number;
  id: string;
  task: string;
  text: string;
  reply: string;
  items: string[];
  status: string;
  source: string;
  active?: Check;
  results: Check[];
};
export type Snapshot = {
  voice?: string;
  presenting?: boolean;
  camera?: string;
  auto: boolean;
  turn?: Turn;
};
const root = "/api/v1/halo";
export const labels: Record<string, string> = {
  live: "实机只读 · LIVE",
  mock: "模拟 · MOCK",
  replay: "历史回放 · REPLAY",
  pending: "等待确认 · REVIEW",
  running: "分析中 · RUNNING",
  complete: "流程结束 · NO MOTION",
  cancelled: "已取消 · CANCELLED",
  failed: "失败 · FAILED",
  interrupted: "已中断 · STOPPED",
  chat: "对话 · CHAT",
  clarify: "待澄清 · CLARIFY",
};
async function post(path: string, body?: unknown) {
  const r = await fetch(root + path, {
    method: "POST",
    headers: body instanceof Blob ? {} : { "Content-Type": "application/json" },
    body: body instanceof Blob ? body : JSON.stringify(body),
  });
  if (!r.ok) throw Error("服务不可用或当前任务未处理 · " + r.status);
  return r;
}
export async function present(query: string) {
  return (await post("/display?" + query)).json();
}
export function ControlsPanel({ page }: { page: number }) {
  const operator = true;
  const { language: lang } = useI18n();
  const t = (cn: string, en: string) =>
    lang === "zh-CN" ? cn : lang === "en-US" ? en : cn + " · " + en;
  const [snap, set] = useState<Snapshot>({ auto: false }),
    [online, link] = useState(false),
    [error, err] = useState(""),
    [text, edit] = useState(""),
    [source, choose] = useState("replay"),
    [voice, say] = useState(""),
    [recording, rec] = useState(false),
    [sending, send] = useState(false);
  const [history, updateHistory] = useState<Turn[]>([]);
  useEffect(() => {
    const value = voice.startsWith("TTS")
      ? "TTS"
      : voice.startsWith("ASR")
        ? "ASR"
        : "";
    post("/voice?value=" + value).catch(() => {});
  }, [voice]);
  const playback = useRef(0);
  function interrupt() {
    playback.current++;
    if (audio.current) {
      audio.current.pause();
      URL.revokeObjectURL(audio.current.src);
    }
    say("");
  }
  const mic = useRef<MediaRecorder | null>(null),
    audio = useRef<HTMLAudioElement | null>(null);
  useEffect(() => {
    let alive = true;
    async function poll() {
      try {
        const r = await fetch(root, {
          cache: "no-store",
          signal: AbortSignal.timeout(3500),
        });
        if (!r.ok) throw Error();
        const x = await r.json();
        if (alive) {
          set(x);
          link(true);
        }
      } catch {
        link(false);
      } finally {
        if (alive) setTimeout(poll, 600);
      }
    }
    poll();
    return () => {
      alive = false;
      mic.current?.stream.getTracks().forEach((t) => t.stop());
      audio.current?.pause();
    };
  }, []);
  const d = snap.turn,
    busy = d && ["pending", "running"].includes(d.status);
  async function run(fn: () => Promise<void>) {
    err("");
    try {
      await fn();
    } catch (e) {
      err(String(e));
    }
  }
  async function submit(value: string) {
    if (!value.trim()) return;
    send(true);
    try {
      const r = await post("/turn", {
        id: crypto.randomUUID(),
        source,
        text: value.trim(),
      });
      const turn: Turn = await r.json();
      edit(turn.status === "clarify" ? turn.text : "");
      if (turn.status !== "cancelled") await speak(turn.reply);
    } finally {
      send(false);
    }
  }
  async function speak(value: string) {
    interrupt();
    const token = playback.current;
    say("TTS · 合成中");
    try {
      const b = await (
        await post("/speak", { id: crypto.randomUUID(), text: value })
      ).blob();
      if (token !== playback.current) return;
      const url = URL.createObjectURL(b),
        a = new Audio(url);
      audio.current = a;
      a.onended = () => {
        URL.revokeObjectURL(url);
        say("");
      };
      await a.play();
      say("TTS · 播放中");
    } catch {
      say("TTS 不可用 · 订单状态独立保留");
    }
  }
  async function record() {
    if (recording) {
      mic.current?.stop();
      rec(false);
      return;
    }
    interrupt();
    say("ASR · 录音中");
    const stream = await navigator.mediaDevices
      .getUserMedia({ audio: true })
      .catch((e) => {
        say("ASR · 麦克风不可用");
        throw e;
      });
    const m = new MediaRecorder(stream);
    mic.current = m;
    m.ondataavailable = (e) =>
      run(async () => {
        stream.getTracks().forEach((t) => t.stop());
        rec(false);
        say("ASR · 识别中");
        try {
          const x = await (await post("/asr", e.data)).json();
          if (!x.text) throw Error("未识别到语音");
          edit(x.text);
          say("ASR · 已识别");
          await submit(x.text);
        } catch (e) {
          say("ASR / 订单处理异常");
          throw e;
        }
      });
    m.start();
    rec(true);
    setTimeout(() => {
      if (m.state === "recording") m.stop();
    }, 25000);
  }
  return (
    <div className="integration" hidden={page !== 0 && page !== 3}>
      <div className="switches">
        <strong>{t("观众屏内容", "Audience feed")}</strong>
        <button
          className={!snap.presenting ? "primary" : ""}
          onClick={() =>
            run(async () => set(await present("predictions=false")))
          }
        >
          {t("演示订单", "Demo orders")}
        </button>
        <button
          className={snap.presenting ? "primary" : ""}
          onClick={() =>
            run(async () => set(await present("predictions=true")))
          }
        >
          {t("语音与只读预测", "Voice & predictions")}
        </button>
        <a
          href="http://127.0.0.1:7860/#runtime"
          target="_blank"
          rel="noreferrer"
        >
          {"π0.5 LAB ↗"}
        </a>
        <a
          href="/scripts"
          target="_blank"
          rel="noreferrer"
        >
          {"脚本总控台 ↗"}
        </a>
        <div style={{ marginLeft: "auto", display: "flex", alignItems: "center", gap: "10px", flexWrap: "wrap" }}>
          <ReceptionBar />
          <span>
            {online
              ? t("任务服务在线", "Task service online")
              : t("任务服务离线", "Task service offline")}
          </span>
        </div>
      </div>
      {(page === 0 || page === 3) && (
        <G1Video
          remote={snap.camera}
          publish={(i) =>
            run(async () =>
              set(
                await present(
                  "view=" + (["stereo", "left_arm", "right_arm"][i] || "all"),
                ),
              ),
            )
          }
        />
      )}
      <div hidden={page !== 0}>
        <div className="switches">
          <strong>{t("新任务来源", "New task source")}</strong>
          <select
            disabled={!!busy || sending}
            value={source}
            onChange={(e) => choose(e.target.value)}
          >
            {["replay", "live", "mock"].map((x) => (
              <option key={x} value={x}>
                {labels[x]}
              </option>
            ))}
          </select>
          <label>
            <input
              type="checkbox"
              checked={snap.auto}
              disabled={!!busy || sending}
              onChange={(e) =>
                run(async () => {
                  const auto = e.target.checked;
                  set((old) => ({ ...old, auto }));
                  set(await (await post("/mode?auto=" + auto)).json());
                })
              }
            />
            {t(" 自动确认模拟与回放", " Auto-confirm mock and replay")}
          </label>
          <span>
            {t(
              "提交后观众屏显示本次任务",
              "Submitting switches the audience feed",
            )}
          </span>
        </div>
        <div className="taskgrid">
          <section>
            <small>{"01　 /　 LIVE CONVERSATION"}</small>
            <h1>{d?.text || "你好，我是小盖。"}</h1>
            <p>
              {d?.reply ||
                "Try saying “Bring me one blue cow and one yellow chick.”"}
            </p>
            {operator && (
              <>
                <textarea
                  placeholder={t(
                    "小盖，帮我拿一个蓝色小牛和一个黄色小鸡",
                    "Bring me one blue cow and one yellow chick",
                  )}
                  value={text}
                  onChange={(e) => edit(e.target.value)}
                />
                <div>
                  <button
                    disabled={!recording && (!!busy || sending || !online)}
                    onClick={() => run(record)}
                  >
                    {recording
                      ? t("结束并识别", "Transcribe")
                      : t("麦克风", "Microphone")}
                  </button>
                  <button
                    disabled={
                      !!busy || sending || !online || recording || !text.trim()
                    }
                    onClick={() => run(() => submit(text))}
                  >
                    {t("提交", "Submit")}
                  </button>
                  <button
                    onClick={() => {
                      interrupt();
                    }}
                  >
                    {t("停止播报", "Interrupt audio")}
                  </button>
                  {d && (
                    <button onClick={() => run(() => speak(d.reply))}>
                      {t("重播", "Replay audio")}
                    </button>
                  )}
                </div>
                <p>{voice}</p>
                <b>{error}</b>
                <details
                  onToggle={(e) => {
                    if (e.currentTarget.open)
                      run(async () => {
                        const r = await fetch(root + "/history");
                        if (r.ok) updateHistory(await r.json());
                      });
                  }}
                >
                  <summary>{t("最近对话与任务", "Recent turns")}</summary>
                  {history.map((h) => (
                    <article key={h.id}>
                      <strong>{h.text}</strong>
                      <p>
                        {labels[h.status]} · {labels[h.source]}
                      </p>
                      {h.reply}
                      <footer>{h.task}</footer>
                    </article>
                  ))}
                </details>
              </>
            )}
          </section>
          <section>
            <small>{"02　 /　 AI BRAIN"}</small>
            <h2>{d ? labels[d.status] : "等待输入 · IDLE"}</h2>
            <p>
              {d ? labels[d.source] : "—"}　{d?.items.length || 0}
              {t(" 件", " items")}
            </p>
            <div className="halostages">
              {[
                [t("感知", "Perception"), !!d],
                [t("理解", "Understanding"), !!d?.items.length],
                [
                  t("决策", "Decision"),
                  !!d?.items.length &&
                    d.status !== "pending" &&
                    d.status !== "cancelled",
                ],
                [t("规划", "Plan"), !!d?.active || !!d?.results.length],
                [t("执行预测", "Predict"), !!d?.results.length],
                [t("核验输出", "Verify"), d?.status === "complete"],
              ].map(([name, done]) => (
                <div key={String(name)} className={done ? "lit" : ""}>
                  {done ? "● " : "○ "}
                  {name}
                </div>
              ))}
            </div>
            {d?.items.map((x, i) => (
              <p key={i}>
                0{i + 1}　{x}　 ·　
                {Math.max(0, Math.min(2, d.results.length - i * 2))}/2
              </p>
            ))}
            {d?.active && d.status === "running" && (
              <p>
                {d.active.skill} · {d.active.toy}
              </p>
            )}
            {operator && d && busy && (
              <>
                {d.status === "pending" && (
                  <button
                    onClick={() =>
                      run(async () => {
                        interrupt();
                        await post("/" + d.id + "/confirm");
                      })
                    }
                  >
                    {t("确认任务", "Confirm")}
                  </button>
                )}
                <button
                  onClick={() =>
                    run(async () => {
                      interrupt();
                      await post("/" + d.id + "/cancel");
                    })
                  }
                >
                  {t("取消任务", "Cancel")}
                </button>
              </>
            )}
            <footer>
              {"TASK　"}
              {d?.task || "—"}
              <br />
              {"TURN　"}
              {d?.id || "—"}
            </footer>
          </section>
          <section>
            <small>{"03　 /　 ROBOT EXECUTION"}</small>
            <h2>
              {t("只读检查 · ", "Read-only · ")}
              {d?.results.length || 0}/{(d?.items.length || 0) * 2}
            </h2>
            {d?.results
              .slice()
              .reverse()
              .map((x) => (
                <article key={x.id}>
                  <strong>
                    {x.skill} ·{" "}
                    {x.skill === "PUT"
                      ? t("通用放置", "Generic placement")
                      : x.toy}
                  </strong>
                  <p>
                    {x.ms
                      ? "#" +
                        x.step +
                        " · " +
                        x.frames +
                        " frames · " +
                        x.ms.toFixed(1) +
                        " ms · 50 × 8"
                      : "MOCK"}
                  </p>
                  {!!x.grip_out && (
                    <b>
                      {t("夹爪越界预测 ", "Gripper out of range ")}
                      {x.grip_out}
                      {t(" 次", " times")}
                    </b>
                  )}
                  <p>{x.vision}</p>
                  <footer>{x.id}</footer>
                </article>
              ))}
            <footer>
              {t(
                "独立样本预测，不代表实际抓取或递交。",
                "Independent predictions only.",
              )}
            </footer>
          </section>
        </div>
      </div>
    </div>
  );
}
