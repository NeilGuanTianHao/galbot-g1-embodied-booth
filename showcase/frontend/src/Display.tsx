import {
  PredictionBrain,
  PredictionConversation,
  PredictionProgress,
  usePrediction,
} from "./Prediction";
import { G1Video } from "./G1Video";
import { useEffect, useState } from "react";
import { motion } from "framer-motion";
import { Focus, Bot, Wifi, WifiOff, Battery, BatteryCharging, BatteryWarning } from "lucide-react";
import { LiveConversation } from "./LiveConversation";
import { Brand, Mode } from "./Brand";
import type { Feed } from "./state";
import { useI18n } from "./i18n";
import { Label } from "./DisplayParts";
import { Brain, Units } from "./Brain";

function Clock() {
  const [now, set] = useState(new Date());
  useEffect(() => {
    const t = setInterval(() => set(new Date()), 1000);
    return () => clearInterval(t);
  }, []);
  return <time>{now.toTimeString().slice(0, 8)}</time>;
}
function BatteryBadge() {
  const [bms, setBms] = useState<{
    online: boolean;
    battery_level: number | null;
    charging: boolean | null;
  }>({ online: false, battery_level: null, charging: null });
  useEffect(() => {
    let alive = true;
    const poll = async () => {
      try {
        const res = await fetch("/api/v1/robot/bms");
        if (!res.ok) return;
        const d = await res.json();
        if (alive) {
          setBms({
            online: !!d.online,
            battery_level:
              typeof d.battery_level === "number" ? d.battery_level : null,
            charging: typeof d.charging === "boolean" ? d.charging : null,
          });
        }
      } catch {
        if (alive) setBms((p) => ({ ...p, online: false }));
      }
    };
    poll();
    const t = setInterval(poll, 5000);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, []);

  const lvl = bms.battery_level;
  const chg = bms.charging;
  const isLow = lvl !== null && lvl < 20 && !chg;
  const isMid = lvl !== null && lvl >= 20 && lvl < 35 && !chg;
  const color = !bms.online || lvl === null
    ? "#94a3b8"
    : chg
      ? "#38bdf8"
      : isLow
        ? "#f87171"
        : isMid
          ? "#fbbf24"
          : "#34d399";
  const borderColor = !bms.online || lvl === null
    ? "rgba(148,163,184,0.35)"
    : chg
      ? "rgba(56,189,248,0.55)"
      : isLow
        ? "rgba(248,113,113,0.65)"
        : isMid
          ? "rgba(251,191,36,0.55)"
          : "rgba(52,211,153,0.5)";
  const bg = chg
    ? "rgba(14,165,233,0.14)"
    : isLow
      ? "rgba(239,68,68,0.16)"
      : "rgba(15,23,42,0.55)";
  const Icon = chg ? BatteryCharging : isLow ? BatteryWarning : Battery;
  const label =
    !bms.online || lvl === null
      ? "电量离线"
      : `${lvl.toFixed(1)}% · ${chg ? "充电中" : isLow ? "低电量" : "未充电"}`;

  return (
    <span
      title="Galbot G1 实时电池电量与充电状态"
      style={{
        display: "inline-flex",
        alignItems: "center",
        gap: "6px",
        padding: "4px 11px",
        borderRadius: "999px",
        border: `1px solid ${borderColor}`,
        background: bg,
        color,
        fontSize: "13px",
        fontWeight: 600,
        letterSpacing: "0.02em",
        whiteSpace: "nowrap",
      }}
    >
      <Icon size={15} />
      <span>{label}</span>
    </span>
  );
}
function Vision({ camera }: { camera?: string }) {
  return (
    <section className="vision">
      <div className="panelHead">
        <h2>
          <Focus />
          <Label id="vision" />
        </h2>
        <span>{"G1 · RGB"}</span>
      </div>
      <G1Video remote={camera} />
    </section>
  );
}
function Execution({ s, online }: Feed) {
  const { t, split, message, item } = useI18n();
  const [headline, detail] = online ? message(s) : split("RECONNECTING");
  const trace = s.trace,
    r = trace?.robot;
  const order = s.parsed ? s.order : null;
  const multi = order?.fulfillment_mode === "BASKET_HANDOVER";
  const failed = !online || !!s.fault || s.status === "CANCELLED";
  const current = s.items.find((v) => v.item_id === (r?.item_id ?? s.current));
  const entry = trace?.intent?.items.find(
    (v) => v.item_id === current?.item_id,
  );
  const itemName = current
    ? item(trace?.intent?.fixture_names ? { ...current, ...entry } : current)
        .filter(Boolean)
        .join(" · ")
    : "";
  const label =
    !online || r?.status === "PAUSED"
      ? "STALE"
      : !r
        ? "UNAVAILABLE"
        : trace?.mode === "LIVE"
          ? "LIVE"
          : "mockTag";
  const Icon = online ? Wifi : WifiOff;
  const reason =
    s.fault === "pick"
      ? "pickReason"
      : s.fault === "place"
        ? "placeReason"
        : null;
  return (
    <div className="journey">
      <section
        className="execution"
        data-task={s.order?.task_id}
        data-turn={trace?.turn_id}
      >
        <motion.div
          key={s.stage + online + s.message.en}
          initial={{ opacity: 0.86 }}
          animate={{ opacity: 1 }}
          className={
            "action " + (failed ? "bad" : s.delivered ? "success" : "")
          }
        >
          <label>
            <Bot />
            <Label id="executionTitle" />
            <span>{t(label)}</span>
          </label>
          <h1 className={headline.length > 26 ? "long" : ""}>{headline}</h1>
          {detail && <p lang="zh-CN">{detail}</p>}
          <div className="step-info">
            {r && <strong>{t("traceStep", r.step)}</strong>}
            {failed && reason && !detail ? (
              <span>{t(reason)}</span>
            ) : current ? (
              <>
                <span title={itemName}>{itemName}</span>
                <strong>{r?.tray_id || current.tray_id}</strong>
              </>
            ) : s.request &&
              !s.conversation?.messages.some(
                (m) => m.turn_id === (trace?.turn_id ?? s.order?.task_id),
              ) ? (
              <bdi translate="no">“{s.request}”</bdi>
            ) : (
              <span>{order?.order_id || t("noOrderYet")}</span>
            )}
          </div>
        </motion.div>
        <div className="fulfill">
          <div className="delivery">
            <div>
              <Label id={!order ? "pending" : multi ? "basket" : "direct"} />
            </div>
            <small className={trace?.result === "FAILED" ? "bad" : ""}>
              {t(
                trace?.result === "FAILED"
                  ? "CHECK_FAILED"
                  : trace?.result === "MOCK_PASS"
                    ? "mockPass"
                    : s.delivered
                      ? "delivered"
                      : multi
                        ? "handover"
                        : order
                          ? "single"
                          : "progress",
              )}
            </small>
          </div>
          <label>
            <Label id={!order ? "progress" : multi ? "placed" : "given"} />
            <b
              className={
                order && order.total_quantity > 999999 ? "large-count" : ""
              }
            >
              {order ? s.completed + " / " + order.total_quantity : "—"}
            </b>
          </label>
          <div className="track">
            <motion.div
              initial={false}
              animate={{
                width: order
                  ? (100 * s.completed) / order.total_quantity + "%"
                  : "0%",
              }}
            />
          </div>
          <div className="counts">
            <span>{t("itemCount", order && s.index ? s.index : "—")}</span>
            <span>{t("remaining", order ? s.remaining : "—")}</span>
          </div>
          <Units s={s} />
        </div>
      </section>
      <footer className="system-bar">
        <div>
          <Icon />
          {t(online ? "CONNECTED" : "STALE")}
        </div>
        <div>{s.order?.task_id || t("noOrder")}</div>
        <div>
          {trace ? t("traceTurn") + " · " + trace.turn_id : t("sensorMissing")}
        </div>
        <div>{t("noNav")}</div>
      </footer>
    </div>
  );
}
export function Display(feed: Feed) {
  const info = usePrediction();
  const task = info.snap.presenting;
  return (
    <main className="tv">
      <div className="canvas">
        <header>
          <Brand />
          <div style={{ marginRight: "auto" }} />
          <BatteryBadge />
          {task ? <span className="mode">{"LIVE FLOW"}</span> : <Mode />}
          <Clock />
        </header>
        <div className="panels">
          <Vision camera={info.snap.camera} />
          {task ? <PredictionBrain {...info} /> : <Brain {...feed} />}
        </div>
        <div className="lower">
          {task ? <PredictionProgress {...info} /> : <Execution {...feed} />}
          {task ? (
            <PredictionConversation {...info} />
          ) : (
            <LiveConversation s={feed.s} online={feed.online} />
          )}
        </div>
      </div>
    </main>
  );
}
