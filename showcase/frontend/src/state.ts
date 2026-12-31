import type { LanguageReading } from "./i18n/languageIO";
import { useEffect, useState } from "react";
export type Item = {
  item_id: string;
  tray_id: string;
  name_en: string;
  name_zh: string;
  image: string;
  enabled: boolean;
  description: string;
};
export type Camera = {
  id: string;
  name: string;
  status: string;
  endpoint: string;
  protocol: string;
  resolution: string;
  fps: string;
  encoding: string;
  enabled: boolean;
  configured: boolean;
};
export type Line = { item_id: string; quantity: number };
export type Order = {
  order_id: string;
  task_id: string;
  items: Line[];
  total_quantity: number;
  fulfillment_mode: string;
  status: string;
};
export type Message = { en: string; zh: string };
export type Entry = {
  turn_id?: string;
  mode?: "MOCK" | "LIVE";
  event_id: string;
  sequence: number;
  timestamp: string;
  event_type: string;
  source: string;
  task_id: string;
  order_id: string;
  stage: string;
  status: string;
  message: Message;
  payload: Record<string, unknown>;
};
export type VoiceStatus =
  | "IDLE"
  | "LISTENING"
  | "TRANSCRIBING"
  | "THINKING"
  | "GENERATING_RESPONSE"
  | "SPEAKING"
  | "ERROR";
export type ConversationMessage = {
  task_id?: string | null;
  turn_id: string;
  message_id: string;
  role: "user" | "assistant";
  content: string;
  language: string | null;
  source: "asr" | "tts";
  timestamp: string;
  mock: boolean;
  status: "PARTIAL" | "FINAL" | "READY" | "SPEAKING" | "COMPLETED" | "FAILED";
};
export type Conversation = {
  mock: boolean;
  session_id: string;
  messages: ConversationMessage[];
  status: VoiceStatus;
  updated_at: string | null;
};
export type MotionCode =
  | "PICKING_FROM_TRAY"
  | "MOVING_TO_RIGHT_TABLE"
  | "PLACING_ITEM_IN_BASKET"
  | "RETURNING_TO_PICKUP_POSITION"
  | "HANDING_OVER_ITEM"
  | "HANDING_OVER_LARGE_BASKET";
export type Unit = {
  item_index: number;
  item_id: string;
  tray_id: string;
  status: string;
};
export type Trace = {
  task_id: string;
  turn_id: string;
  phase: string | null;
  stages: Record<string, string>;
  mode: "MOCK" | "LIVE";
  sequence: number;
  perception: { audio?: boolean; language?: string | null; asr?: string };
  intent: {
    intent: "ORDER_ITEMS";
    fixture_names: boolean;
    items: (Line & Pick<Item, "name_en" | "name_zh" | "tray_id">)[];
    total: number;
  } | null;
  decision: {
    strategy: "SINGLE_HANDOVER" | "BASKET_HANDOVER";
    reason: "ONE_ITEM" | "MULTIPLE_ITEMS";
  } | null;
  plan: {
    cycle: MotionCode[];
    repeat: number;
    final: MotionCode | null;
    items: Line[];
  } | null;
  robot:
    | (Unit & {
        step: number;
        action: MotionCode;
        completed: number;
        remaining: number;
      })
    | null;
  checks: Record<
    string,
    { result: "MOCK_PASS" | "FAILED"; item_index: number }
  >;
  result: "MOCK_PASS" | "FAILED" | null;
};
export type Snapshot = {
  trace?: Trace | null;
  units?: Unit[];
  conversation?: Conversation;
  sequence: number;
  mode: string;
  items: Item[];
  cameras: Camera[];
  camera: string;
  display_count: number;
  audio: string;
  input_language?: LanguageReading;
  output_language?: LanguageReading;
  robot: string;
  order: Order | null;
  stage: string;
  status: string;
  message: Message;
  completed: number;
  remaining: number;
  current: string;
  phase: string;
  visited: string[];
  milestones?: string[];
  parsed: boolean;
  request: string;
  fault: string;
  index: number;
  delivered: boolean;
};
export async function api<T = Snapshot>(
  path: string,
  method = "GET",
  data?: unknown,
): Promise<T> {
  const file = data instanceof FormData;
  const res = await fetch("/api/v1/" + path, {
    method,
    headers: file || !data ? {} : { "Content-Type": "application/json" },
    body: file ? data : JSON.stringify(data),
    cache: "no-store",
    signal: AbortSignal.timeout(6000),
  });
  if (!res.ok) {
    const msg = (await res.json().catch(() => ({}))).detail;
    throw Error(typeof msg === "string" ? msg : "Invalid input");
  }
  return res.json();
}
export function newer<T extends { sequence: number }>(
  old: T | undefined,
  next: T,
) {
  return !old || next.sequence > old.sequence ? next : old;
}
export function useFeed(role: string) {
  const [s, set] = useState<Snapshot>(),
    [online, connect] = useState(false),
    [logs, log] = useState<{ time: number; code?: number }[]>([]);
  useEffect(() => {
    let disposed = false,
      socket: WebSocket,
      retry = 0,
      latest = -1;
    function record(code?: number) {
      log((prev) => [{ time: Date.now(), code }, ...prev].slice(0, 20));
    }
    async function refresh() {
      try {
        const value = await api("state/snapshot");
        if (disposed) return;
        latest = Math.max(latest, value.sequence);
        set((prev) => newer(prev, value));
        if (socket.readyState === 1) connect(true);
      } catch {
        if (!disposed) socket.close();
      }
    }
    let scheduled = 0;
    function open() {
      socket = new WebSocket(
        "ws://" + location.host + "/ws/v1/events?role=" + role,
      );
      socket.onopen = () => {
        record();
        refresh();
      };
      socket.onmessage = (e) => {
        const ev: Entry = JSON.parse(e.data);
        // One committed transition can deliver several messages in the same frame.
        if (ev.sequence > latest && !scheduled) {
          scheduled = window.setTimeout(() => {
            scheduled = 0;
            refresh();
          }, 12);
        }
      };
      socket.onclose = (e) => {
        if (!disposed) {
          record(e.code);
          connect(false);
          retry = window.setTimeout(open, 1400);
        }
      };
    }
    open();
    const timer = setInterval(refresh, 5000);
    return () => {
      disposed = true;
      clearInterval(timer);
      clearTimeout(retry);
      clearTimeout(scheduled);
      socket.close();
    };
  }, [role]);
  return { s, online, logs };
}
export type Feed = ReturnType<typeof useFeed> & { s: Snapshot };
