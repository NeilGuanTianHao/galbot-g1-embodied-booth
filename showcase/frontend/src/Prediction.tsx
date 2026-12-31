import { useEffect, useState, useRef } from "react";
import { BrainCircuit, MessagesSquare, Bot } from "lucide-react";
import { labels, type Snapshot, type Turn } from "./ControlsPanel";
import { useI18n } from "./i18n";
import { Label } from "./DisplayParts";

type Info = { snap: Snapshot; online: boolean; history: Turn[] };
export function usePrediction() {
  const [info, set] = useState<Info>({
    snap: { auto: false },
    online: false,
    history: [],
  });
  useEffect(() => {
    let alive = true,
      last = "",
      history: Turn[] = [];
    async function poll() {
      try {
        const res = await fetch("/api/v1/halo", {
          cache: "no-store",
          signal: AbortSignal.timeout(3000),
        });
        if (!res.ok) throw Error();
        const snap: Snapshot = await res.json();
        if (snap.presenting && snap.turn && last !== snap.turn.id) {
          const r = await fetch("/api/v1/halo/history", {
            signal: AbortSignal.timeout(3000),
          });
          if (r.ok) {
            history = (await r.json()).slice(1, 6).reverse();
            last = snap.turn.id;
          }
        }
        if (alive) set({ snap, online: true, history });
      } catch {
        if (alive) set((x) => ({ ...x, online: false }));
      } finally {
        if (alive) setTimeout(poll, 550);
      }
    }
    poll();
    return () => {
      alive = false;
    };
  }, []);
  return info;
}
function useWords() {
  const { language } = useI18n();
  return (zh: string, en: string) =>
    language === "zh-CN" ? zh : language === "en-US" ? en : zh + " · " + en;
}
export function PredictionBrain({ snap, online }: Info) {
  const w = useWords(),
    d = snap.turn,
    count = d?.items.length || 0,
    last = d?.results.at(-1);
  const rows = [
    [w("感知", "Perception"), d?.text],
    [
      w("理解", "Understanding"),
      count ? d?.items.join(" · ") : d && labels[d.status],
    ],
    [w("决策", "Decision"), d && labels[d.status]],
    [w("规划", "Planning"), count ? count + " × (GRASP → PUT)" : null],
    [
      w("执行", "Execution"),
      d?.status === "running"
        ? d.active?.skill + " · " + d.active?.toy
        : last?.skill,
    ],
    [
      w("验证", "Verification"),
      last ? (last.ms ? last.ms.toFixed(1) + " ms · 50 × 8" : "MOCK") : null,
    ],
  ];
  return (
    <section className="mission brain">
      <div className="panelHead">
        <h2>
          <BrainCircuit />
          <Label id="brain" />
        </h2>
        <span>{online ? (d ? labels[d.source] : "—") : "STALE"}</span>
      </div>
      <div className="predictRows">
        {rows.map(([name, value]) => (
          <div key={name}>
            <span>{name}</span>
            <strong>{value || "—"}</strong>
          </div>
        ))}
      </div>
    </section>
  );
}
export function PredictionProgress({ snap, online }: Info) {
  const d = snap.turn,
    w = useWords(),
    last = d?.results.at(-1);
  const risk = d?.results.reduce((sum, x) => sum + (x.grip_out || 0), 0) || 0;
  return (
    <div className="journey">
      <section className="execution readonly">
        <div className="panelHead">
          <h2>
            <Bot />
            <Label id="executionTitle" />
          </h2>
          <span>{w("仅预测 · 未动作", "No motion")}</span>
          <strong>
            {d?.results.length || 0} / {(d?.items.length || 0) * 2}
          </strong>
        </div>
        <div className="roItems">
          {d?.items.map((toy, i) => (
            <span key={i}>
              {toy}　{Math.min(2, Math.max(0, d.results.length - i * 2))}/2
            </span>
          ))}
          {!!risk && (
            <b>
              {w("夹爪越界", "Grip range")} × {risk}
            </b>
          )}
        </div>
        <p>{last?.vision || d?.reply || w("等待输入", "Waiting for input")}</p>
      </section>
      <footer className="system-bar">
        <div>{online ? "● ONLINE" : "STALE"}</div>
        <div>{"TASK " + (d?.task || "—")}</div>
        <div>{"TURN " + (d?.id || "—")}</div>
      </footer>
    </div>
  );
}
export function PredictionConversation({ snap, online, history }: Info) {
  const { t } = useI18n(),
    d = snap.turn,
    log = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (log.current) log.current.scrollTop = log.current.scrollHeight;
  }, [d?.id, d?.reply]);
  return (
    <section className="conversation">
      <div className="panelHead">
        <h2>
          <MessagesSquare />
          {t("liveConversation")}
        </h2>
        <span>{online ? snap.voice || "G1" : "STALE"}</span>
      </div>
      <div ref={log} className="chat-log" role="log">
        {d &&
          [...history, d].map((x) => (
            <div key={x.id} data-turn={x.id}>
              {[x.text, x.reply].map((text, i) => (
                <div
                  key={i}
                  className={"utterance " + (i ? "assistant" : "user")}
                >
                  <div className="message-meta">
                    <strong>{i ? t("speakerG1") : t("userInput")}</strong>
                    <span>
                      {x.created
                        ? new Date(x.created * 1000).toLocaleTimeString()
                        : ""}
                    </span>
                  </div>
                  <div className="bubble">
                    <span className="speech-text">{text}</span>
                  </div>
                </div>
              ))}
            </div>
          ))}
      </div>
    </section>
  );
}
