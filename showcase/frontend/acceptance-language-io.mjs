import { chromium } from "playwright";
import { mkdirSync } from "node:fs";
import assert from "node:assert/strict";

const base = "http://127.0.0.1:8766";
const out = "../docs/language-interaction/";
mkdirSync(out, { recursive: true });
const browser = await chromium.launch({
  channel: process.platform === "win32" ? "chrome" : undefined,
});
const problems = [];
// V1.1 Chromium rectangles measured before this change (x, y, width, height).
const baseline = {
  1920: [
    [58, 115, 1148.609375, 725],
    [59, 191, 1146.609375, 584.171875],
    [1232.609375, 115, 629.375, 725],
  ],
  2560: [
    [77.328125, 153.328125, 1531.5, 966.65625],
    [78.328125, 254.328125, 1529.5, 779.546875],
    [1643.484375, 153.328125, 839.1875, 966.65625],
  ],
  3840: [
    [116, 230, 2297.234375, 1450],
    [117, 381, 2295.234375, 1170.328125],
    [2465.234375, 230, 1258.75, 1450],
  ],
};
try {
  const ctx = await browser.newContext({
    viewport: { width: 1920, height: 1080 },
  });
  const tv = await ctx.newPage(),
    op = await ctx.newPage();
  const snapshot = async () =>
    (await ctx.request.get(base + "/api/v1/state/snapshot")).json();
  const post = async (path, data) => {
    const response = await ctx.request.post(base + "/api/v1/demo/" + path, {
      data,
    });
    assert.equal(response.status(), 200, await response.text());
    return response.json();
  };
  const reset = () => post("reset");
  const patch = (data) => post("language-io", data);
  const input = (code, status = "IDENTIFIED") => ({
    detected_language: { code, status, source: "asr" },
  });
  const output = (code, status = "SPEAKING") => ({
    output_language: { code, status, source: "tts" },
  });
  const io = op.locator(".language-io");
  const expectChannel = async (i, text) =>
    io
      .locator(".io-channel")
      .nth(i)
      .locator(".io-value")
      .filter({ hasText: text })
      .waitFor();
  const check = async (a, b) =>
    Promise.all([expectChannel(0, a), expectChannel(1, b)]);
  const shot = async (name) => {
    await tv.waitForTimeout(320);
    await tv.screenshot({ path: out + name + ".png" });
    await io.screenshot({ path: out + "monitor-" + name + ".png" });
  };
  const layout = async (tag) => {
    const errors = await tv.evaluate(async (baseline) => {
      await document.fonts.ready;
      const q = (s) => document.querySelector(s);
      const bounds = (e) => e.getBoundingClientRect();
      const bad = [];
      for (const e of document.querySelectorAll(
        ".canvas,.panels,.mission,.order,.lower,.journey,.caption,footer,.language-io,.io-head,.io-card,.io-channel,.io-channel h3,.io-value,.io-value>*",
      )) {
        if (
          e.scrollWidth > e.clientWidth + 2 ||
          e.scrollHeight > e.clientHeight + 2
        )
          bad.push([
            e.className,
            e.tagName,
            e.scrollWidth,
            e.clientWidth,
            e.scrollHeight,
            e.clientHeight,
          ]);
      }
      for (const [i, name] of [".vision", ".optics", ".mission"].entries()) {
        const { x, y, width, height } = bounds(q(name));
        if (
          [x, y, width, height].some(
            (v, j) =>
              !(i === 2 && j === 3) &&
              Math.abs(v - baseline[innerWidth][i][j]) > 0.5,
          )
        )
          bad.push(name + " changed");
      }
      const left = bounds(q("footer")),
        right = bounds(q(".conversation"));
      if (
        left.right >= right.left ||
        right.top < bounds(q(".mission")).bottom ||
        right.bottom > innerHeight
      )
        bad.push("panel collision");
      if (
        document.documentElement.scrollWidth > innerWidth ||
        document.documentElement.scrollHeight > innerHeight
      )
        bad.push("page scroll");
      return bad;
    }, baseline);
    const clipped = await io
      .locator(
        ".io-card,.io-head,.io-channel,.io-channel h3,.io-value,.io-value>*",
      )
      .evaluateAll((nodes) =>
        nodes
          .filter(
            (n) =>
              n.scrollHeight > n.clientHeight + 2 ||
              n.scrollWidth > n.clientWidth + 2,
          )
          .map((n) => n.className + " " + n.tagName),
      );
    errors.push(...clipped);
    if (errors.length) {
      problems.push([tag, errors]);
      console.log(tag, errors);
    }
  };
  let connections = 0,
    closed = 0,
    recovered = false;
  tv.on("websocket", (socket) => {
    if (socket.url().includes("/ws/v1/events")) {
      connections++;
      socket.on("close", () => closed++);
    }
  });
  tv.on("response", (response) => {
    if (
      closed >= 1 &&
      connections >= 3 &&
      response.url().endsWith("/state/snapshot") &&
      response.ok()
    )
      recovered = true;
  });
  for (const p of [op, tv]) {
    p.on("pageerror", (e) => problems.push(String(e)));
    p.on("console", (m) => {
      if (m.type() === "error") problems.push(m.text());
    });
    p.setDefaultTimeout(9000);
  }
  await reset();
  await Promise.all([op.goto(base + "/operator"), tv.goto(base + "/display")]);
  await op.locator(".services").waitFor();
  await op
    .locator("[data-language-for=operatorLang]")
    .selectOption("bilingual");
  await op.locator("nav button").nth(5).click();
  await tv.locator(".conversation").waitFor();
  assert.equal(await tv.locator(".language-io").count(), 0);
  await check("NOT CONFIGURED", "NOT CONFIGURED");
  assert.equal(
    await io
      .locator("button,input,select,textarea,a,video,audio,form,bdi")
      .count(),
    0,
  );
  assert.equal(await io.locator(".io-channel").count(), 2);
  assert.match(await io.innerText(), /MOCK/);
  await layout("default");
  await shot("not-configured");
  const pairs = [
    ["zh-CN", "zh-CN"],
    ["zh-CN", "en-US"],
    ["en-US", "zh-CN"],
    ["en-US", "en-US"],
  ];
  const names = {
    "zh-CN": "Chinese (Mandarin)",
    "en-US": "English",
    "en-GB": "English (UK)",
    "ja-JP": "Japanese",
    "ko-KR": "Korean",
    "fr-FR": "French",
    "de-DE": "German",
  };
  for (const [a, b] of pairs) {
    await patch({ ...input(a), ...output(b) });
    await check(names[a], names[b]);
    await shot(a + "-to-" + b);
  }
  for (const [code, label] of Object.entries(names)) {
    const before = await snapshot();
    let s = await patch(input(code));
    assert.deepEqual(s.output_language, before.output_language);
    await expectChannel(0, label);
    const next = await patch(output(code));
    assert.deepEqual(next.input_language, s.input_language);
    await expectChannel(1, label);
  }
  console.log("PASS four pairs and seven independently mapped codes");
  for (const [a, b] of [
    ["WAITING_FOR_INPUT", "WAITING_FOR_OUTPUT"],
    ["DETECTING", "PREPARING"],
    ["ERROR", "ERROR"],
    ["UNKNOWN", "UNKNOWN"],
  ]) {
    await patch({ ...input(null, a), ...output(null, b) });
    await check(a.replaceAll("_", " "), b.replaceAll("_", " "));
    await layout(a);
  }
  await patch({ ...input("zh-CN"), ...output("de-DE", "COMPLETED") });
  await check("已识别", "输出完成");
  await patch(input("es-ES"));
  await check("未知语言", "German");
  await shot("unknown");
  await patch(input(null, "NOT_CONFIGURED"));
  await check("服务未配置", "German");
  await patch({ ...input("ja-JP"), ...output(null, "NOT_CONFIGURED") });
  await check("Japanese", "服务未配置");
  await patch({ ...input("zh-CN"), ...output("en-US") });
  await Promise.all([tv.reload(), op.reload()]);
  await tv.locator(".conversation").waitFor();
  await op.locator("nav button").nth(5).click();
  await check("中文（普通话）", "英语");
  assert.equal(connections, 2);
  const frozen = await snapshot();
  for (const width of [1920, 2560, 3840]) {
    await tv.setViewportSize({ width, height: (width * 9) / 16 });
    for (const lang of ["zh-CN", "en-US", "bilingual"]) {
      await op.locator("[data-language-for=operatorLang]").selectOption(lang);
      await op.locator('[data-language-for="displayLang"]').selectOption(lang);
      await tv.locator('html[data-language="' + lang + '"]').waitFor();
      await check(
        lang === "zh-CN" ? "中文（普通话）" : "Chinese (Mandarin)",
        lang === "zh-CN" ? "英语" : "English",
      );
      await layout(width + " " + lang);
    }
    if (width !== 1920) await shot("display-" + width);
  }
  assert.equal((await snapshot()).sequence, frozen.sequence);
  assert.deepEqual(problems, []);
  console.log("PASS state labels, reload, UI independence and 9 layouts");
  await tv.setViewportSize({ width: 1920, height: 1080 });
  await reset();
  const priorClosures = closed;
  const task = await post("scenarios/multi", {
    interval: 0.22,
    failure: "websocket",
  });
  await tv.locator(".order .line").first().waitFor();
  await tv.locator('[data-status="COMPLETED"]').waitFor();
  await check("Chinese (Mandarin)", "Chinese (Mandarin)");
  await patch({ ...input("en-US"), ...output("zh-CN") });
  await check("English", "Chinese (Mandarin)");
  await tv.locator(".action h1").filter({ hasText: "Reconnecting" }).waitFor();
  assert.equal(closed, priorClosures + 1);
  assert.equal(connections, 2);
  const before = await snapshot();
  const changed = await patch(input("fr-FR"));
  for (const k of [
    "order",
    "stage",
    "completed",
    "remaining",
    "cursor",
    "fault",
    "output_language",
  ])
    assert.deepEqual(before[k], changed[k]);
  await check("French", "中文（普通话）");
  await tv.locator(".action p").filter({ hasText: "等待恢复" }).waitFor();
  assert.ok(recovered && connections === 3);
  assert.equal((await snapshot()).order.task_id, task.order.task_id);
  await shot("reconnected");
  await post("resume");
  await tv
    .locator(".action h1")
    .filter({ hasText: "PLACING ITEM IN BASKET" })
    .waitFor();
  await patch({ ...input("zh-CN"), ...output("en-US", "COMPLETED") });
  await check("Chinese (Mandarin)", "输出完成");
  await shot("mission");
  await tv
    .locator(".action h1")
    .filter({ hasText: "TASK COMPLETED" })
    .waitFor();
  const final = await snapshot();
  assert.equal(final.completed, 3);
  assert.equal(final.order.task_id, task.order.task_id);
  await reset();
  await check("NOT CONFIGURED", "NOT CONFIGURED");
  assert.deepEqual(problems, []);
  console.log(
    "PASS WebSocket disconnect, missed update, reconnect snapshot, order continuity, no controls",
  );
} finally {
  await browser.close();
}
