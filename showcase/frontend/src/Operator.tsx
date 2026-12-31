import { ControlsPanel, present } from "./ControlsPanel";
import { useState, useEffect, type FormEvent } from "react";
import {
  LayoutDashboard,
  Clapperboard,
  Box,
  Camera as CamIcon,
  ScrollText,
  Activity,
  ExternalLink,
  Play,
  Square,
  RotateCcw,
  Plus,
  Trash2,
  ChevronRight,
  Monitor,
  Package,
  ShoppingBasket,
  Radio,
  Save as SaveIcon,
} from "lucide-react";
import {
  api,
  type Feed,
  type Item,
  type Camera,
  type Entry,
  type Line,
  type Snapshot,
} from "./state";
import { Brand, Mode } from "./Brand";
import { LanguageInteraction } from "./LanguageInteraction";
import { ItemPic } from "./DisplayParts";
import {
  useI18n,
  useLanguage,
  languages,
  type Language,
  type Key,
} from "./i18n";
import { errorKey, codeKey } from "./i18n/terminology";
type Run = (path: string, method?: string, body?: unknown) => Promise<void>;
type Props = Feed & { run: Run; busy: boolean };
const sections = [
  ["dashboard", LayoutDashboard],
  ["demo", Clapperboard],
  ["items", Box],
  ["cameras", CamIcon],
  ["events", ScrollText],
  ["system", Activity],
] as const;
function Services({ s, online }: Feed) {
  const { t, code } = useI18n();
  const list = [
    [t("backend"), online ? "ONLINE" : "UNKNOWN"],
    [t("frontend"), "READY"],
    [t("socket"), online ? "CONNECTED" : "RECONNECTING"],
    [
      t("public"),
      online ? (s.display_count ? "CONNECTED" : "NO_DISPLAY") : "UNKNOWN",
    ],
    [t("adapter"), online ? s.robot : "UNKNOWN"],
    [t("audio"), s.audio],
    [t("gateway"), "NOT_CONFIGURED"],
    ...s.cameras.map((cam) => [code(cam.id), cam.status]),
  ];
  return (
    <div className="services">
      {list.map(([k, v]) => (
        <div key={k}>
          <span>{k}</span>
          <code
            className={
              /READY|^ONLINE|^CONNECTED/.test(v)
                ? "ok"
                : /OFFLINE|ERROR|RECONNECTING/.test(v)
                  ? "bad"
                  : ""
            }
          >
            <i className="led" />
            {code(v)}
          </code>
        </div>
      ))}
    </div>
  );
}
function Status({ s }: { s: Snapshot }) {
  const { t, code, message, split } = useI18n();
  const [headline, detail] = message(s);
  const title = s.phase ? code(s.phase) : t("taskStatus");
  const reason =
    s.fault === "pick"
      ? "pickReason"
      : s.fault === "place"
        ? "placeReason"
        : s.fault === "restart"
          ? "restart"
          : s.fault === "websocket"
            ? "readyToResume"
            : null;
  return (
    <div className="summary">
      <Radio />
      <div>
        <small>{title}</small>
        <h2 className={s.fault ? "bad" : ""}>{headline}</h2>
        {detail && <p lang="zh-CN">{detail}</p>}
        {reason && !detail && <p>{split(reason)[0]}</p>}
        {s.parsed && (
          <p className="orderSummary">
            {s.order?.items
              .map((line) => line.item_id + " × " + line.quantity)
              .join("　→　")}
          </p>
        )}
      </div>
      <div>
        <small>{s.order?.order_id || t("noOrder")}</small>
        <h2>{s.order ? s.completed + " / " + s.order.total_quantity : "—"}</h2>
        <p>
          {t(
            !s.order
              ? "waiting"
              : s.order.fulfillment_mode === "BASKET_HANDOVER"
                ? "placed"
                : "given",
          )}
        </p>
      </div>
    </div>
  );
}
function Controls({ s, run, busy }: Props) {
  const { t } = useI18n();
  const active = s.status === "RUNNING" || !!s.fault;
  return (
    <div className="buttons">
      {s.fault && (
        <button
          className="primary"
          disabled={busy}
          onClick={() => run("demo/resume")}
        >
          <Play />
          {t("resume")}
        </button>
      )}
      <button disabled={!active || busy} onClick={() => run("demo/stop")}>
        <Square />
        {t("stop")}
      </button>
      <button disabled={busy} onClick={() => run("demo/reset")}>
        <RotateCcw />
        {t("reset")}
      </button>
    </div>
  );
}
const failures = {
  none: "none",
  pick: "pick",
  place: "place",
  audio: "audioFault",
  camera: "camera",
  websocket: "websocket",
  cancel: "cancel",
  parse: "parse",
  robot: "robot",
  safety: "safety",
} as const;
function Demo(props: Props) {
  const { t, item: itemName } = useI18n();
  const { s, run, busy } = props;
  const enabled = s.items.filter((i) => i.enabled);
  const [lines, set] = useState<Line[]>([
    { item_id: enabled[0]?.item_id || "", quantity: 1 },
  ]);
  const [flow, setFlow] = useState("B");
  const [scenario, setScenario] = useState("E");
  const [interval, pace] = useState(1.5),
    [failure, fail] = useState("none");
  const disabled = busy || s.status === "RUNNING" || !!s.fault;
  function update(i: number, patch: Partial<Line>) {
    set(lines.map((l, j) => (i === j ? { ...l, ...patch } : l)));
  }
  return (
    <>
      <Status s={s} />
      <Controls {...props} />
      <article>
        <h3>{t("settings")}</h3>
        <div className="row">
          <label>
            {t("interval")} · {interval.toFixed(1)} {t("second")}
            <input
              type="range"
              min=".2"
              max="5"
              step=".1"
              value={interval}
              onChange={(e) => pace(+e.target.value)}
            />
          </label>
          <label>
            {t("scenario")}
            <select value={failure} onChange={(e) => fail(e.target.value)}>
              {Object.entries(failures).map(([key, id]) => (
                <option key={key} value={key}>
                  {t(id)}
                </option>
              ))}
            </select>
          </label>
        </div>
        <div className="buttons">
          {["single", "multi"].map((p, i) => (
            <button
              key={p}
              disabled={disabled || (!i && failure === "place")}
              onClick={() =>
                run("demo/scenarios/" + p, "POST", { interval, failure })
              }
            >
              {i ? <ShoppingBasket /> : <Package />}
              {t(i ? "multiDemo" : "singleDemo")}
            </button>
          ))}
        </div>
      </article>
      <article>
        <h3>
          {t("showcaseFlow")} <small>{t("mockTag")}</small>
        </h3>
        <div className="row">
          <label>
            {t("flowScenario")}
            <select
              name="flow"
              value={flow}
              onChange={(e) => setFlow(e.target.value)}
            >
              {(["A", "B", "C", "D", "E", "F", "G", "H"] as const).map((k) => (
                <option key={k} value={k}>
                  {t(`flow${k}` as const)}
                </option>
              ))}
            </select>
          </label>
          <button
            name="start-flow"
            className="primary"
            disabled={disabled}
            onClick={() =>
              run("demo/intelligence", "POST", { scenario: flow, interval })
            }
          >
            <Play />
            {t("startFlow")}
          </button>
        </div>
      </article>
      <article>
        <h3>
          {t("liveConversation")} <small>{t("mockTag")}</small>
        </h3>
        <div className="row">
          <label>
            {t("chatScenario")}
            <select
              name="conversation-scenario"
              value={scenario}
              onChange={(e) => setScenario(e.target.value)}
            >
              {(["A", "B", "C", "D", "E", "F", "G", "H", "I"] as const).map(
                (id) => (
                  <option key={id} value={id}>
                    {t(`chat${id}` as const)}
                  </option>
                ),
              )}
            </select>
          </label>
          <button
            name="play-conversation"
            disabled={busy || s.status === "RUNNING"}
            onClick={() =>
              run("demo/conversation/play", "POST", { scenario, interval })
            }
          >
            <Play />
            {t("playConversation")}
          </button>
          <button
            name="stop-conversation"
            disabled={busy || s.status === "RUNNING"}
            onClick={() => run("demo/conversation/stop")}
          >
            <Square />
            {t("stopConversation")}
          </button>
        </div>
      </article>
      <article>
        <h3>
          {t("custom")} <small>{t("ordered")}</small>
        </h3>
        {!enabled.length && <p>{t("noItems")}</p>}
        {lines.map((l, i) => (
          <div className="row" key={i}>
            <code>{String(i + 1).padStart(2, "0")}</code>
            <select
              aria-label={t("item") + " " + i}
              value={l.item_id}
              onChange={(e) => update(i, { item_id: e.target.value })}
            >
              {enabled.map((item) => (
                <option key={item.item_id} value={item.item_id}>
                  {item.item_id} · {itemName(item).filter(Boolean).join(" / ")}
                </option>
              ))}
            </select>
            <input
              type="number"
              aria-label={t("quantity") + " " + i}
              min="1"
              value={l.quantity || ""}
              onChange={(e) => update(i, { quantity: +e.target.value })}
            />
            <button
              aria-label={t("remove")}
              disabled={lines.length === 1}
              onClick={() => set(lines.filter((_, j) => j !== i))}
            >
              <Trash2 />
            </button>
          </div>
        ))}
        <div className="buttons">
          <button
            disabled={!enabled.length}
            onClick={() =>
              set([...lines, { item_id: enabled[0].item_id, quantity: 1 }])
            }
          >
            <Plus />
            {t("add")}
          </button>
          <b>
            {t("total")}　{lines.reduce((a, b) => a + b.quantity, 0)}
          </b>
          <button
            className="primary"
            disabled={disabled || !enabled.length}
            onClick={() =>
              run("demo/orders", "POST", { items: lines, interval, failure })
            }
          >
            <Play />
            {t("start")}
          </button>
        </div>
      </article>
    </>
  );
}
function save(e: FormEvent<HTMLFormElement>, path: string, run: Run) {
  e.preventDefault();
  const fields = Object.fromEntries(new FormData(e.currentTarget));
  run(path, "PUT", { ...fields, enabled: !!fields.enabled });
}
function Items({ s, run }: Props) {
  const [invalid, setInvalid] = useState("");
  const { t } = useI18n();
  return (
    <>
      {s.items.map((item: Item) => (
        <article key={item.item_id}>
          <h3>
            {item.item_id}
            <small>
              {item.tray_id}　·　{t("fixed")}
            </small>
          </h3>
          <div className="row">
            <span className="thumb">
              <ItemPic item={item} />
            </span>
            <label>
              <span className="upload">
                {t("image")} · {t("format")}
              </span>
              <input
                type="file"
                className="fileInput"
                aria-label={t("image")}
                accept="image/jpeg,image/png,image/webp"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) {
                    const form = new FormData();
                    form.append("file", file);
                    run(
                      "config/items/" + item.item_id + "/image",
                      "POST",
                      form,
                    );
                  }
                  e.target.value = "";
                }}
              />
            </label>
          </div>
          <form
            noValidate
            onSubmit={(e) => {
              const data = new FormData(e.currentTarget);
              if (
                !String(data.get("name_en") ?? "").trim() ||
                !String(data.get("name_zh") ?? "").trim()
              ) {
                e.preventDefault();
                setInvalid(item.item_id);
                return;
              }
              setInvalid("");
              save(e, "config/items/" + item.item_id, run);
            }}
            onInput={() => setInvalid("")}
          >
            {invalid === item.item_id && (
              <p className="bad" role="alert">
                {t("requiredNames")}
              </p>
            )}
            <div className="row">
              <label>
                {t("name_en")}
                <input
                  name="name_en"
                  required
                  maxLength={30}
                  defaultValue={item.name_en}
                />
              </label>
              <label>
                {t("name_zh")}
                <input
                  name="name_zh"
                  required
                  maxLength={16}
                  defaultValue={item.name_zh}
                />
              </label>
            </div>
            <label>
              {t("description")}
              <input
                name="description"
                placeholder={t("optional")}
                maxLength={300}
                defaultValue={item.description}
              />
            </label>
            <Save enabled={item.enabled} />
          </form>
        </article>
      ))}
    </>
  );
}
function Save({ enabled }: { enabled: boolean }) {
  const { t } = useI18n();
  return (
    <div className="buttons">
      <label>
        <input type="checkbox" name="enabled" defaultChecked={enabled} />{" "}
        {t("enabled")}
      </label>
      <button>
        <SaveIcon />
        {t("save")}
      </button>
    </div>
  );
}
function Cameras({ s, run }: Props) {
  const { t, code } = useI18n();
  const [pending, confirm] = useState<{
    path: string;
    fields: Record<string, unknown>;
  } | null>(null);
  return (
    <>
      <p>{t("cameraHelp")}</p>
      {pending && (
        <dialog
          ref={(d) => {
            if (d && !d.open) d.showModal();
          }}
          onCancel={() => confirm(null)}
        >
          <h3>{t("confirmClear")}</h3>
          <div className="buttons">
            <button onClick={() => confirm(null)}>{t("dismiss")}</button>
            <button
              className="primary"
              onClick={() => {
                run(pending.path, "PUT", pending.fields);
                confirm(null);
              }}
            >
              {t("confirm")}
            </button>
          </div>
        </dialog>
      )}
      {s.cameras.map((cam: Camera) => (
        <article key={cam.id}>
          <h3>
            {code(cam.id)}
            <small>{code(cam.status)}</small>
            <button
              disabled={cam.id === s.camera || !cam.enabled}
              onClick={() => run("config/cameras/" + cam.id + "/select")}
            >
              <Monitor />
              {t(cam.id === s.camera ? "selected" : "show")}
            </button>
          </h3>
          <form
            onSubmit={(e) => {
              save(
                e,
                "config/cameras/" + cam.id,
                async (path, method, body) => {
                  const fields = body as Record<string, unknown>;
                  if (fields.clear)
                    confirm({
                      path,
                      fields: { ...fields, endpoint: "", clear: true },
                    });
                  else await run(path, method, body);
                },
              );
              const form = e.currentTarget;
              const field = form.elements.namedItem(
                "endpoint",
              ) as HTMLInputElement;
              field.value = "";
              const clear = form.elements.namedItem(
                "clear",
              ) as HTMLInputElement;
              clear.checked = false;
            }}
          >
            <div className="row">
              <label>
                {t("protocol")}
                <select name="protocol" defaultValue={cam.protocol}>
                  {["", "WebRTC", "MJPEG", "RTSP Gateway", "Other"].map((p) => (
                    <option key={p} value={p}>
                      {p ? code(p) : t("unspecified")}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                {t("endpoint")}
                <input
                  type="password"
                  autoComplete="new-password"
                  name="endpoint"
                  placeholder={cam.configured ? "••••••••" : ""}
                />
              </label>
              <label>
                <input type="checkbox" name="clear" /> {t("clear")}
              </label>
            </div>
            <div className="row">
              {(["resolution", "fps", "encoding"] as const).map((k) => (
                <label key={k}>
                  {t(k)}
                  <input name={k} maxLength={40} defaultValue={cam[k]} />
                </label>
              ))}
            </div>
            <Save enabled={cam.enabled} />
          </form>
        </article>
      ))}
    </>
  );
}
function TableText({ parts }: { parts: readonly [string, string] }) {
  return (
    <>
      {parts[0]}
      {parts[1] && (
        <small className="table-sub" lang="zh-CN">
          {parts[1]}
        </small>
      )}
    </>
  );
}
function Events({ s }: Props) {
  const { t, message, split, code } = useI18n();
  const [rows, set] = useState<Entry[]>([]),
    [type, filter] = useState(""),
    [scope, select] = useState("All"),
    [asc, sort] = useState(false),
    [limit, more] = useState(500),
    [err, error] = useState("");
  useEffect(() => {
    let stale = false;
    api<Entry[]>("events?limit=" + limit)
      .then((v) => {
        if (!stale) {
          set(v);
          error("");
        }
      })
      .catch(() => {
        if (!stale) error("historyError");
      });
    return () => {
      stale = true;
    };
  }, [s.sequence, limit]);
  const shown = rows.filter(
    (r) =>
      (!type || r.event_type === type) &&
      (scope === "All" ||
        (scope === "Failures"
          ? ["FAILED", "CONNECTION_LOST", "SAFETY_STOP", "OFFLINE"].includes(
              r.status,
            )
          : scope === "Current"
            ? r.task_id === s.order?.task_id
            : r.task_id && r.task_id !== s.order?.task_id)),
  );
  return (
    <article>
      <h3>
        {t("stream")}
        <small>{t("records", shown.length)}</small>
      </h3>
      <div className="row">
        <select
          aria-label={t("scope")}
          value={scope}
          onChange={(e) => select(e.target.value)}
        >
          {(["All", "Current", "History", "Failures"] as const).map((k) => (
            <option key={k} value={k}>
              {t(k)}
            </option>
          ))}
        </select>
        <select
          aria-label={t("eventType")}
          value={type}
          onChange={(e) => filter(e.target.value)}
        >
          <option value="">{t("allEvents")}</option>
          {[...new Set(rows.map((r) => r.event_type))].sort().map((k) => (
            <option key={k} value={k}>
              {codeKey(k) === "UNKNOWN" ? k : code(k) + " · " + k}
            </option>
          ))}
        </select>
        <button onClick={() => sort(!asc)}>
          {t(asc ? "oldest" : "newest")}
        </button>
      </div>
      {err ? (
        <p className="bad">{t("historyError")}</p>
      ) : (
        !shown.length && <p>{t("noEvents")}</p>
      )}
      <div className="table">
        <table>
          <thead>
            <tr>
              {(
                ["timestamp", "source", "ids", "status", "payload"] as const
              ).map((key) => (
                <th key={key}>
                  <TableText parts={split(key)} />
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {(asc ? shown.reverse() : shown).map((r) => (
              <tr key={r.event_id}>
                <td>
                  {r.timestamp}
                  <br />
                  {r.event_id}
                </td>
                <td>
                  {codeKey(r.event_type) !== "UNKNOWN" && (
                    <div>{code(r.event_type)}</div>
                  )}
                  <code>{r.event_type}</code>
                  {typeof r.payload.cause === "string" && (
                    <div className="bad">
                      <code>{r.payload.cause}</code>
                    </div>
                  )}
                  <br />
                  {r.source === "mock"
                    ? t("simSource")
                    : r.source === "system"
                      ? t("sysSource")
                      : r.source}
                </td>
                <td>
                  {r.order_id}
                  <br />
                  {r.task_id}
                  {r.turn_id && (
                    <>
                      <br />
                      {r.turn_id}
                    </>
                  )}
                  <br />
                  {r.mode} · {r.sequence}
                </td>
                <td>
                  <TableText parts={split(codeKey(r.status))} />
                </td>
                <td>
                  <details>
                    <summary>
                      <TableText parts={message(r)} />
                    </summary>
                    <code>{JSON.stringify(r)}</code>
                  </details>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {rows.length === limit && (
        <button onClick={() => more(limit + 200)}>{t("older")}</button>
      )}
    </article>
  );
}
function LanguagePick({
  id,
  value,
  set,
}: {
  id: "operatorLang" | "displayLang";
  value: Language;
  set: (v: Language) => void;
}) {
  const { t } = useI18n();
  return (
    <label className="langPicker">
      {t(id)}
      <select
        data-language-for={id}
        value={value}
        onChange={(e) => set(e.target.value as Language)}
      >
        {languages.map((k) => (
          <option key={k} value={k}>
            {t(k)}
          </option>
        ))}
      </select>
    </label>
  );
}
export function Operator(
  feed: Feed & { changeLanguage: (lang: Language) => void },
) {
  const { t, language, split } = useI18n();
  const [tv, setTv] = useLanguage("display");

  const [page, go] = useState(0),
    [notice, tell] = useState<Key | "">(""),
    [busy, lock] = useState(false);
  const { s, online, logs } = feed;
  const run: Run = async (path, method = "POST", data) => {
    lock(true);
    tell("");
    try {
      await api(path, method, data);
      if (path.includes("/demo/") || path.startsWith("demo/"))
        await present("predictions=false");
      const match = path.match(/cameras\/(stereo|left_arm|right_arm)\/select/);
      if (match) await present("view=" + match[1]);
      tell("updated");
    } catch (e) {
      tell(errorKey(e));
    } finally {
      lock(false);
    }
  };
  const props = { ...feed, run, busy: busy || !online };
  const Panel = [null, Demo, Items, Cameras, Events, null][page];
  return (
    <main className="op">
      <aside>
        <Brand />
        <p>{t("console")}</p>
        <nav>
          {sections.map(([name, Icon], i) => (
            <button
              title={t(name)}
              key={name}
              className={page === i ? "active" : ""}
              onClick={() => {
                go(i);
                tell("");
              }}
            >
              <Icon />
              <span>
                {split(name)[0]}
                {split(name)[1] && <small>{split(name)[1]}</small>}
              </span>
            </button>
          ))}
        </nav>
        <Mode />
      </aside>
      <div className="workspace">
        <header>
          <div>
            <small>{t("hmi")}</small>
            <h1>{t(sections[page][0])}</h1>
          </div>
          <div className="header-right">
            <div className="languages">
              <LanguagePick
                id="operatorLang"
                value={language}
                set={feed.changeLanguage}
              />
              <LanguagePick id="displayLang" value={tv} set={setTv} />
            </div>
            <a href="/display" target="_blank" rel="noreferrer">
              <Monitor />
              {t("public")}
              <ExternalLink />
            </a>
          </div>
        </header>
        {!online && <p className="bad">{t("stale")}</p>}
        {notice && (
          <button
            className={"notice " + (notice !== "updated" ? "bad" : "ok")}
            onClick={() => tell("")}
          >
            {notice !== "updated" && t("ERROR") + " · "}
            {t(notice)}　×
          </button>
        )}
        <ControlsPanel page={page} />
        {Panel ? (
          <Panel {...props} />
        ) : (
          <>
            {!page && (
              <>
                <Status s={s} />
                <div className="buttons">
                  <button className="primary" onClick={() => go(1)}>
                    {t("demo")} <ChevronRight />
                  </button>
                  <Controls {...props} />
                </div>
              </>
            )}
            <article>
              <h3>{t("serviceStatus")}</h3>
              <Services {...feed} />
            </article>
            {page === 5 && (
              <article>
                <LanguageInteraction s={s} />
                <h3>
                  {t("connections")} <small>{t("socket")}</small>
                </h3>
                {logs.map((v, i) => (
                  <p key={i}>
                    {new Date(v.time).toLocaleTimeString(
                      language === "zh-CN" ? "zh-CN" : "en-US",
                    )}
                    　
                    {v.code === undefined
                      ? t("connectedLog")
                      : t("disconnectedLog") + " · " + v.code}
                  </p>
                ))}
                <p>{t("hardware")}</p>
              </article>
            )}
          </>
        )}
      </div>
    </main>
  );
}
