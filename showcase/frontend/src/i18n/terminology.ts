import en from "./locales/en-US.json";
import zh from "./locales/zh-CN.json";
import type { Message } from "../state";
export type Key = keyof typeof en;
export const catalogs = { "en-US": en, "zh-CN": zh } satisfies Record<
  string,
  Record<Key, string>
>;
export const phases = [
  "PERCEIVE",
  "UNDERSTAND",
  "PLAN",
  "ACT",
  "VERIFY",
] as const;
export const terms = [
  ...phases,
  "ORDER_PARSED",
  "ORDER_UNDERSTANDING",
  "TASK_PLANNING",
  "PICKING_FROM_TRAY",
  "MOVING_TO_RIGHT_TABLE",
  "PLACING_ITEM_IN_BASKET",
  "RETURNING_TO_PICKUP_POSITION",
  "HANDING_OVER_ITEM",
  "HANDING_OVER_LARGE_BASKET",
  "COMPLETED",
] as const satisfies readonly Key[];
export function pair(key: Key): Message {
  return { en: en[key], zh: zh[key] };
}

// Only normalize the legacy simulator's exact text. Preserve arbitrary event details.
const legacy: Partial<Record<Key, readonly [string, string[]]>> = {
  ORDER_PARSED: ["Order confirmed", ["订单解析完成", "订单确认完毕"]],
  ORDER_UNDERSTANDING: [
    "Understanding",
    ["正在理解顾客需求", "正在解析商品与数量"],
  ],
  TASK_PLANNING: ["Planning task", ["规划抓取与交付顺序"]],
  PICKING_FROM_TRAY: ["Picking from tray", ["正在从托盘抓取"]],
  MOVING_TO_RIGHT_TABLE: [
    "Moving to right table",
    ["已抓取 · 正在平移至右侧桌子"],
  ],
  PLACING_ITEM_IN_BASKET: ["Placing in basket", ["正在放入大号篮子"]],
  RETURNING_TO_PICKUP_POSITION: [
    "Returning to pickup",
    ["已放入大号篮子 · 返回抓取位置"],
  ],
  HANDING_OVER_ITEM: ["Handing over item", ["正在将玩偶递给桌对面的顾客"]],
  HANDING_OVER_LARGE_BASKET: [
    "Handing over basket",
    ["正在将大号篮子递给桌对面的顾客"],
  ],
  COMPLETED: ["Mission complete", ["交付成功 · 任务完成"]],
};
export function codeKey(code: string): Key {
  const k = Object.hasOwn(en, code) ? code : code.replaceAll(" ", "_");
  return Object.hasOwn(en, k) ? (k as Key) : "UNKNOWN";
}
export function eventText(
  stage: string,
  message: Partial<Message> = {},
): Message {
  const key = codeKey(stage),
    old = legacy[key];
  const fallback = pair(key);
  return {
    en: !message.en || message.en === old?.[0] ? fallback.en : message.en,
    zh: !message.zh || old?.[1].includes(message.zh) ? fallback.zh : message.zh,
  };
}
const failures: Record<string, Key> = {
  "Disabled item · 订单包含已停用商品": "disabled",
  "Quantity exceeds browser precision": "precision",
  "Placement requires a multi-item order": "multiRequired",
  "Stop or resume the current demo first": "conflict",
  "No fault to recover": "noFault",
  "Camera disabled": "cameraDisabled",
  "Max 3 MiB": "largeFile",
  "Request too large": "largeFile",
  "Invalid image · JPEG / PNG / WebP only": "badImage",
  "Unknown ID": "unknownId",
  "Mock only": "mockOnly",
};
export function errorKey(e: unknown): Key {
  if (
    e instanceof TypeError ||
    (e instanceof Error && e.name === "TimeoutError")
  )
    return "network";
  if (!(e instanceof Error)) return "requestError";
  return Object.hasOwn(failures, e.message)
    ? failures[e.message]
    : e.message.startsWith("Invalid input")
      ? "invalid"
      : "requestError";
}
