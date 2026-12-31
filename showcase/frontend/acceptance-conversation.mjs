import { chromium } from "playwright";
import { mkdirSync } from "node:fs";
import assert from "node:assert/strict";

const base = "http://127.0.0.1:8766";
const out = "../docs/conversation/";
mkdirSync(out, { recursive: true });
const browser = await chromium.launch({
  channel: process.platform === "win32" ? "chrome" : undefined,
});
try {
  const size = (width) => ({ width, height: (width * 9) / 16 });
  const ctx = await browser.newContext({
    viewport: size(1920),
    reducedMotion: "reduce",
  });
  ctx.setDefaultTimeout(8500);
  const op = await ctx.newPage(),
    tv = await ctx.newPage();
  const problems = [],
    frames = [];
  for (const p of [op, tv]) p.on("pageerror", (e) => problems.push(e.message));
  let connections = 0,
    closed = 0;
  tv.on("websocket", (ws) => {
    if (!ws.url().includes("/ws/v1/events")) return;
    connections++;
    ws.on("close", () => closed++);
    ws.on("framereceived", ({ payload }) => frames.push(JSON.parse(payload)));
  });
  const snap = async () =>
    (await ctx.request.get(base + "/api/v1/state/snapshot")).json();
  const post = async (path, data) => {
    const r = await ctx.request.post(base + "/api/v1/demo/" + path, { data });
    assert.equal(r.status(), 200, await r.text());
    return r.json();
  };
  const send = (data) => post("conversation/events", data);
  const status = (state) =>
    tv.locator('.voice-state[data-state="' + state + '"]').waitFor();
  const log = tv.locator(".chat-log");
  const rows = tv.locator(".utterance");
  const body = tv.locator(".speech-text");
  const reset = async () => {
    await post("reset");
    await tv.locator(".chat-empty").waitFor();
    await status("IDLE");
  };
  const shot = async (name, page = tv) => {
    await page.evaluate(() => document.fonts.ready);
    await page.screenshot({ path: out + name + ".png" });
  };
  const check = async (full = false) => {
    const metrics = await tv.evaluate(async () => {
      await document.fonts.ready;
      const q = (s) => document.querySelector(s),
        rect = (s) => q(s).getBoundingClientRect();
      const box = rect(".chat-log"),
        log = q(".chat-log");
      const visible = [...document.querySelectorAll(".utterance")].filter(
        (node) => {
          const b = node.getBoundingClientRect();
          return b.top >= box.top - 1 && b.bottom <= box.bottom + 1;
        },
      ).length;
      const clipped = [
        ...document.querySelectorAll(
          ".canvas,.mission,.fulfill,.conversation,.message-meta,.bubble,.panelHead,.voice-state,.journey,footer",
        ),
      ]
        .filter(
          (n) =>
            n.scrollWidth > n.clientWidth + 2 ||
            n.scrollHeight > n.clientHeight + 2,
        )
        .map((n) => n.className);
      return {
        visible,
        clipped,
        fit:
          document.documentElement.scrollHeight <= innerHeight &&
          document.documentElement.scrollWidth <= innerWidth &&
          log.scrollWidth <= log.clientWidth + 1 &&
          rect(".mission").bottom < rect(".conversation").top &&
          rect(".vision").right < rect(".conversation").left &&
          rect(".conversation").bottom < innerHeight,
        bottom:
          Math.abs(log.scrollHeight - log.clientHeight - log.scrollTop) < 2,
        font: parseFloat(getComputedStyle(q(".bubble")).fontSize),
      };
    });
    assert.deepEqual(metrics.clipped, []);
    assert(
      metrics.fit && metrics.bottom && metrics.font >= 19,
      JSON.stringify(metrics),
    );
    if (full)
      assert(
        metrics.visible >= 4 && metrics.visible <= 6,
        JSON.stringify(metrics),
      );
    return metrics.visible;
  };
  await post("reset");
  await Promise.all([op.goto(base + "/operator"), tv.goto(base + "/display")]);
  await tv.locator(".chat-empty").waitFor();
  await status("IDLE");
  assert.match(await log.innerText(), /WAITING FOR CONVERSATION/);
  await shot("waiting");
  await op.locator("nav button").nth(1).click();
  const scenario = op.locator('[name="conversation-scenario"]');
  assert.equal(await scenario.locator("option").count(), 9);
  await shot("controls", op);
  await scenario.selectOption("A");
  await op.locator("input[type=range]").press("Home");
  await op.locator('[name="play-conversation"]').click();
  await status("LISTENING");
  const languages = {
    A: ["zh-CN", "en-US"],
    B: ["en-US", "zh-CN"],
    C: ["zh-CN", "zh-CN"],
    D: ["en-US", "en-US"],
  };
  for (const id of ["A", "B", "C", "D", "F", "G", "H", "I", "E"]) {
    if (id !== "A") {
      await reset();
      await post("conversation/play", {
        scenario: id,
        interval: id === "F" ? 0.55 : ["H", "G"].includes(id) ? 0.32 : 0.15,
      });
    }
    if (id === "I") {
      await status("ERROR");
      assert.equal(await rows.count(), 0);
      await shot("I-error");
      continue;
    }
    let partial;
    if (id === "F") {
      const draft = tv.locator("[data-status=PARTIAL]");
      await draft.waitFor();
      partial = await draft.getAttribute("data-id");
      assert.match(await draft.innerText(), /临时识别/);
      await shot("F-partial");
    }
    if (id === "G") {
      await status("GENERATING_RESPONSE");
      assert.equal(await rows.count(), 1);
      await shot("G-generating");
    }
    if (id === "H") {
      await status("SPEAKING");
      await tv.locator("[data-status=SPEAKING]").waitFor();
      await shot("H-speaking");
    }
    const count = id === "E" ? 6 : 2;
    await tv
      .locator("[data-status=COMPLETED]")
      .nth(count / 2 - 1)
      .waitFor();
    await status("IDLE");
    const { messages } = (await snap()).conversation;
    assert.equal(await rows.count(), count);
    assert.deepEqual(
      await body.allTextContents(),
      messages.map((m) => m.content),
    );
    assert.equal(await rows.locator("time").count(), count);
    assert.equal(
      await rows.locator("small").filter({ hasText: "MOCK" }).count(),
      count,
    );
    for (let i = 0; i < count; i += 2) {
      assert.equal(messages[i].turn_id, messages[i + 1].turn_id);
      assert.equal(messages[i].role, "user");
      assert.equal(messages[i + 1].role, "assistant");
    }
    if (partial) assert.equal(messages[0].message_id, partial);
    if (languages[id]) {
      assert.deepEqual(
        messages.map((m) => m.language),
        languages[id],
      );
      assert.deepEqual(
        await body.evaluateAll((nodes) => nodes.map((n) => n.lang)),
        languages[id],
      );
      assert(
        (await tv.locator(".user .bubble").boundingBox()).x >
          (await tv.locator(".assistant .bubble").boundingBox()).x,
      );
    }
    await check(id === "E");
    if (id !== "E") await shot(id + "-final");
    console.log("PASS", id, count);
  }
  const original = (await snap()).conversation;
  for (const width of [1920, 2560, 3840]) {
    await tv.setViewportSize(size(width));
    for (const mode of ["zh-CN", "en-US", "bilingual"]) {
      await op.locator("[data-language-for=displayLang]").selectOption(mode);
      await tv.locator('html[data-language="' + mode + '"]').waitFor();
      await tv.waitForTimeout(100);
      assert.deepEqual(
        await body.allTextContents(),
        original.messages.map((m) => m.content),
      );
      const visible = await check(true);
      console.log(width, mode, "visible", visible);
      await shot("E-" + width + "-" + mode);
    }
  }
  await tv.setViewportSize(size(1920));
  await tv.reload();
  await rows.nth(5).waitFor();
  assert.deepEqual((await snap()).conversation, original);
  await log.hover();
  await tv.mouse.wheel(0, -1200);
  await tv.waitForFunction(
    () => document.querySelector(".chat-log").scrollTop === 0,
  );
  assert.equal(await tv.evaluate(() => scrollY), 0);
  const raw =
    "请确认一下 Panda #27，" + "A".repeat(96) + "\n  保留空格 & <hello>。";
  const event = {
    event_id: "unique",
    turn_id: "mixed",
    message_id: "mixed1",
    status: "FINAL",
    transcript: raw,
    detected_language: "zh-CN",
  };
  await send(event);
  await status("THINKING");
  assert.equal(await body.last().textContent(), raw);
  const seq = (await snap()).sequence;
  await send(event);
  assert.equal((await snap()).sequence, seq);
  await check();
  await shot("mixed");
  console.log("PASS restored session, inner scroll, mixed text, idempotence");
  const priorClosures = closed;
  await reset();
  const started = await post("scenarios/multi", {
    failure: "websocket",
    interval: 0.55,
  });
  await tv
    .locator(".action h1")
    .filter({ hasText: "PICKING FROM TRAY" })
    .waitFor();
  await tv.waitForTimeout(80);
  await shot("order");
  await status("RECONNECTING");
  await shot("disconnected");
  const before = await snap(),
    n = connections;
  const missing = {
    ...event,
    event_id: "missed",
    message_id: "missed",
    turn_id: "turn2",
    transcript: "断线期间的新消息。",
  };
  await send(missing);
  await tv.locator(".action p").filter({ hasText: "等待恢复" }).waitFor();
  await tv.locator('[data-id="missed"]').waitFor();
  assert.equal(connections, n + 1);
  assert.equal(closed, priorClosures + 1);
  const current = await snap();
  for (const key of [
    "order",
    "fault",
    "stage",
    "completed",
    "remaining",
    "cursor",
    "current",
  ])
    assert.deepEqual(current[key], before[key]);
  assert.deepEqual(
    await body.allTextContents(),
    current.conversation.messages.map((m) => m.content),
  );
  const spoken = frames.find(
    (e) =>
      e.event_type === "TTS_STARTED" && e.task_id === started.order.task_id,
  );
  assert.equal(
    spoken.payload.response_text,
    current.conversation.messages.find(
      (m) => m.turn_id === started.order.task_id && m.role === "assistant",
    ).content,
  );
  await shot("reconnected");
  await post("resume");
  await tv
    .locator(".action h1")
    .filter({ hasText: "TASK COMPLETED" })
    .waitFor({ timeout: 20000 });
  const done = await snap();
  assert.equal(done.order.task_id, started.order.task_id);
  assert.equal(done.completed, 3);
  const states = frames
    .filter((f) => f.event_type === "CONVERSATION_STATUS_UPDATED")
    .map((f) => f.payload.status);
  for (const expected of [
    "LISTENING",
    "TRANSCRIBING",
    "THINKING",
    "GENERATING_RESPONSE",
    "SPEAKING",
    "IDLE",
    "ERROR",
  ])
    assert(states.includes(expected));
  assert.deepEqual(problems, []);
  await reset();
  console.log(
    "PASS socket snapshot, task identity, submitted TTS text, all states, 3/3",
  );
} finally {
  await browser.close();
}
