import {
  BrainCircuit,
  AudioLines,
  ListChecks,
  Split,
  Workflow,
  Activity,
  ShieldCheck,
  Check,
  X,
} from "lucide-react";
import { useI18n, type Key } from "./i18n";
import { ItemPic, Label } from "./DisplayParts";
import type { Feed, Trace, MotionCode, Snapshot } from "./state";

const stages = [
  ["PERCEPTION", AudioLines],
  ["UNDERSTANDING", ListChecks],
  ["DECISION", Split],
  ["PLANNING", Workflow],
  ["EXECUTION", Activity],
  ["VERIFICATION", ShieldCheck],
] as const;
const titles: Record<MotionCode, Key> = {
  PICKING_FROM_TRAY: "tracePick",
  MOVING_TO_RIGHT_TABLE: "traceMove",
  PLACING_ITEM_IN_BASKET: "tracePlace",
  RETURNING_TO_PICKUP_POSITION: "traceReturn",
  HANDING_OVER_ITEM: "traceDirect",
  HANDING_OVER_LARGE_BASKET: "traceBasket",
};
const stateLabels: Record<string, Key> = {
  RUNNING: "unitActive",
  FAILED: "actionFailed",
  PENDING: "tracePending",
};
export function OrderSummary({ s }: { s: Snapshot }) {
  const { t, item } = useI18n();
  const intent = s.trace?.intent;
  const order = s.parsed ? s.order : null;
  const lines = intent?.items ?? order?.items ?? [];
  const products = Array.from(new Set(lines.map((v) => v.item_id))).map(
    (id) => {
      const configured = s.items.find((v) => v.item_id === id)!;
      const entry = intent?.items.find((v) => v.item_id === id);
      return intent?.fixture_names ? { ...configured, ...entry } : configured;
    },
  );
  if (!order)
    return (
      <span className={s.fault === "parse" ? "bad" : "muted"}>
        {t(s.fault === "parse" ? "PARSE_ERROR" : "noOrderYet")}
      </span>
    );
  return (
    <div className="order">
      <div className="intent-label">
        {t(intent?.intent ?? "currentOrder")}
        <span>{t("traceTotal", intent?.total ?? order.total_quantity)}</span>
      </div>
      <div className="brain-products">
        {products.map((v) => {
          const [name, zh] = item(v);
          return (
            <div
              key={v.item_id}
              className={
                "line" +
                (s.current === v.item_id && !s.delivered ? " selected" : "")
              }
              title={[name, zh, v.tray_id].filter(Boolean).join(" · ")}
            >
              <ItemPic item={v} />
              <div>
                <b>{name}</b>
                {zh && <small>{zh}</small>}
              </div>
              <strong>
                ×
                {lines
                  .filter((l) => l.item_id === v.item_id)
                  .reduce((n, l) => n + l.quantity, 0)}
              </strong>
            </div>
          );
        })}
      </div>
    </div>
  );
}
function Plan({ plan }: { plan: NonNullable<Trace["plan"]> }) {
  const { t } = useI18n();
  return (
    <div className="route" tabIndex={0} aria-label={t("tracePlan")}>
      {plan.cycle.map((step, i) => (
        <div key={step} data-step={step}>
          <i>{i + 1}</i>
          <Label id={titles[step]} />
        </div>
      ))}
      {plan.final && (
        <div className="final-step" data-step={plan.final}>
          <i>{plan.cycle.length + 1}</i>
          <Label id={titles[plan.final]} />
        </div>
      )}
    </div>
  );
}
function Checks({ trace }: { trace: Trace }) {
  const { t } = useI18n();
  const keys = [
    ["PICK", "checkPick"],
    ["PLACE", "checkPlace"],
    ["HANDOVER", "checkGive"],
  ] as const;
  return (
    <div className="checks">
      {keys
        .filter(
          ([k]) =>
            k !== "PLACE" || trace.decision?.strategy === "BASKET_HANDOVER",
        )
        .map(([k, key]) => {
          const check = trace.checks[k];
          const pass = check?.result === "MOCK_PASS";
          return (
            <div
              key={k}
              data-result={check?.result}
              title={t(
                check ? (pass ? "mockPass" : "CHECK_FAILED") : "traceWait",
              )}
            >
              {check ? pass ? <Check /> : <X /> : <i>—</i>}
              <Label id={key} />
            </div>
          );
        })}
    </div>
  );
}
export function Brain({ s, online }: Feed) {
  const { t, code } = useI18n();
  const trace = s.trace,
    p = trace?.perception,
    d = trace?.decision,
    r = trace?.robot;
  const none = <span className="muted">{t("traceWait")}</span>;
  const contents = [
    p?.audio ? (
      <div className="heard">
        <span>
          <Label id="audioIn" />
        </span>
        <strong>{p.language || "—"}</strong>
        {p.asr && (
          <span>
            <Label id="heard" />
          </span>
        )}
      </div>
    ) : (
      none
    ),
    <OrderSummary s={s} />,
    d ? (
      <div className="strategy">
        <b>{t(d.strategy)}</b>
        <small>{t(d.reason)}</small>
      </div>
    ) : (
      none
    ),
    trace?.plan ? <Plan plan={trace.plan} /> : none,
    r ? (
      <div className="motion-state">
        <b>
          <Label id={r.status === "RUNNING" ? r.action : titles[r.action]} />
        </b>
        <small>
          {r.item_id && <>{r.item_id}　</>}
          {stateLabels[r.status] ? t(stateLabels[r.status]) : code(r.status)}
          <span>
            {r.completed} / {r.completed + r.remaining} ·{" "}
            {t("shortRemaining", r.remaining)}
          </span>
        </small>
      </div>
    ) : (
      none
    ),
    trace ? <Checks trace={trace} /> : none,
  ];
  return (
    <section
      className="mission brain"
      data-task={trace?.task_id}
      data-turn={trace?.turn_id}
    >
      <div className="panelHead">
        <h2>
          <BrainCircuit />
          <Label id="brain" />
        </h2>
        <span>
          {t(
            !online
              ? "STALE"
              : !trace
                ? "UNAVAILABLE"
                : trace.mode === "MOCK"
                  ? "mockTag"
                  : "LIVE",
          )}
        </span>
      </div>
      <div className="stages">
        {stages.map(([name, Icon], index) => (
          <div
            key={name}
            className="phase"
            data-stage={name}
            data-state={trace?.stages[name]}
            aria-current={trace?.phase === name ? "step" : undefined}
          >
            <div className="phase-name">
              <Icon />
              <div>
                <Label id={name} />
                {name === "PLANNING" && trace?.plan && (
                  <small className="repeat">
                    {trace.plan.final
                      ? t("traceEach", trace.plan.repeat)
                      : t("traceSingle")}
                  </small>
                )}
              </div>
            </div>
            <div className="phase-content">{contents[index]}</div>
          </div>
        ))}
      </div>
    </section>
  );
}
export function Units({ s }: { s: Snapshot }) {
  const { t, code, item } = useI18n();
  if (!s.parsed || !s.order) return null;
  const total = s.order.total_quantity;
  if (total === 1)
    return (
      <div className="milestones">
        {(["ORDER", "PICK", "MOVE", "HANDOVER", "COMPLETE"] as const).map(
          (stage) => (
            <span
              key={stage}
              className={s.milestones?.includes(stage) ? "reached" : ""}
            >
              <Label id={stage} />
            </span>
          ),
        )}
      </div>
    );
  return (
    <div className="units">
      {s.units?.map((unit) => {
        const product = s.items.find((v) => v.item_id === unit.item_id)!;
        const entry = s.trace?.intent?.items.find(
          (v) => v.item_id === unit.item_id,
        );
        const [title, zh] = item(
          s.trace?.intent?.fixture_names ? { ...product, ...entry } : product,
        );
        return (
          <div
            key={unit.item_index}
            data-unit={unit.item_index}
            data-state={unit.status}
            className={unit.item_index === s.index ? "current" : ""}
          >
            <b title={[title, zh, unit.tray_id].join(" ")}>
              {String(unit.item_index).padStart(2, "0")} · {title}
            </b>
            <small>
              {stateLabels[unit.status]
                ? t(stateLabels[unit.status])
                : code(unit.status)}
            </small>
          </div>
        );
      })}
    </div>
  );
}
