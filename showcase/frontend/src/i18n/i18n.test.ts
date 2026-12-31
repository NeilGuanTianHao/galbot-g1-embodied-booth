import { it, expect } from "vitest";
import ts from "typescript";
import {
  defaults,
  translator,
  validLanguage,
  storageKey,
  languages,
} from "./index";
import { catalogs, terms, codeKey, eventText } from "./terminology";
it("uses independent role defaults and rejects unknown preferences", () => {
  expect(defaults).toEqual({ operator: "zh-CN", display: "bilingual" });
  expect(storageKey("operator")).not.toBe(storageKey("display"));
  expect(validLanguage("display", "bad")).toBe("bilingual");
  expect(validLanguage("operator", null)).toBe("zh-CN");
  for (const lang of languages)
    expect(validLanguage("display", lang)).toBe(lang);
});
it("matches every key, nonempty value and interpolation parameter", () => {
  const en = catalogs["en-US"],
    zh = catalogs["zh-CN"];
  expect(Object.keys(en).sort()).toEqual(Object.keys(zh).sort());
  for (const key of Object.keys(en) as (keyof typeof en)[]) {
    const parameters = (v: string) => v.match(/\{\w+\}/g)?.sort() ?? [];
    expect(en[key].trim()).toBeTruthy();
    expect(zh[key].trim()).toBeTruthy();
    expect(parameters(en[key])).toEqual(parameters(zh[key]));
    for (const lang of languages)
      expect(translator(lang).t(key, 3)).not.toMatch(/undefined|\{n\}/);
  }
});
it("preserves exact mission terms", () => {
  expect(terms.map((id) => translator("bilingual").t(id))).toEqual([
    "PERCEIVE · 感知",
    "UNDERSTAND · 理解",
    "PLAN · 规划",
    "ACT · 执行",
    "VERIFY · 验证",
    "ORDER RECEIVED · 已接收订单",
    "ORDER UNDERSTANDING · 订单理解",
    "TASK PLANNING · 任务规划",
    "PICKING FROM TRAY · 正在从托盘抓取",
    "MOVING TO RIGHT TABLE · 正在移动至右侧桌面",
    "PLACING ITEM IN BASKET · 正在将商品放入篮子",
    "RETURNING TO PICKUP POSITION · 正在返回抓取位置",
    "HANDING OVER ITEM · 正在递交商品",
    "HANDING OVER LARGE BASKET · 正在递交大号篮子",
    "TASK COMPLETED · 任务完成",
  ]);
});
it("uses message text, keeps TTS events specific and maps only legacy phrases", () => {
  const raw = { en: "Responding", zh: "正在确认订单" };
  expect(eventText("ORDER_PARSED", raw)).toEqual(raw);
  expect(
    eventText("COMPLETED", {
      en: "Mission complete",
      zh: "交付成功 · 任务完成",
    }),
  ).toEqual({ en: "TASK COMPLETED", zh: "任务完成" });
  expect(eventText("TASK_PLANNING", { en: "New plan" })).toEqual({
    en: "New plan",
    zh: "任务规划",
  });
  expect(raw.en).toBe("Responding");
});
it("keeps the two item names separate", () => {
  const item = {
    name_en: "Bear",
    name_zh: "小熊",
    enabled: true,
    item_id: "ITEM_01",
    tray_id: "TRAY_01",
    description: "",
    image: "",
  };
  expect(translator("zh-CN").item(item)).toEqual(["小熊", ""]);
  expect(translator("en-US").item(item)).toEqual(["Bear", ""]);
  expect(translator("bilingual").item(item)).toEqual(["Bear", "小熊"]);
});
it("resolves all camera, protocol and status codes", () => {
  for (const code of [
    "stereo",
    "left_arm",
    "right_arm",
    "WebRTC",
    "RTSP Gateway",
    "Other",
    "MJPEG",
    "MOCK SIMULATOR READY",
    "NOT_CONFIGURED",
    "CONNECTION_LOST",
    "SAFETY_STOP",
    "READY",
    "CONNECTED",
    "RECONNECTING",
    "OFFLINE",
    "NO_DISPLAY",
    "RUNNING",
    "CANCELLED",
    "IDLE",
    "ONLINE",
    "FAILED",
    "COMPLETED",
  ])
    expect(codeKey(code), code).not.toBe("UNKNOWN");
});
it("has no fixed text or accessible labels embedded in view JSX", () => {
  const files = import.meta.glob("../*.tsx", {
    eager: true,
    query: "?raw",
    import: "default",
  }) as Record<string, string>;
  expect(Object.keys(files).length).toBeGreaterThanOrEqual(4);
  const found: string[] = [];
  for (const [name, src] of Object.entries(files)) {
    const file = ts.createSourceFile(
      name,
      src,
      ts.ScriptTarget.Latest,
      true,
      ts.ScriptKind.TSX,
    );
    function visit(node: ts.Node) {
      if (ts.isJsxText(node) && /[a-zA-Z\u4e00-\u9fff]/.test(node.text))
        found.push(node.text);
      if (
        ts.isJsxAttribute(node) &&
        ["title", "placeholder", "aria-label", "alt"].includes(
          node.name.getText(),
        ) &&
        node.initializer &&
        ts.isStringLiteral(node.initializer) &&
        node.initializer.text
      )
        found.push(node.getText());
      ts.forEachChild(node, visit);
    }
    visit(file);
  }
  expect(found).toEqual([]);
});
