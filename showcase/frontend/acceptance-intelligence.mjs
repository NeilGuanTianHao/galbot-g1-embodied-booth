import { chromium } from "playwright";
import { mkdirSync } from "node:fs";
import assert from "node:assert/strict";

const base = "http://127.0.0.1:8766";
const out = "../docs/intelligence/";
mkdirSync(out, { recursive: true });
const browser = await chromium.launch({
  channel: process.platform === "win32" ? "chrome" : undefined,
});
const size = (width) => ({ width, height: (width * 9) / 16 });
try {
  const ctx = await browser.newContext({
    viewport: size(1920),
    reducedMotion: "reduce",
  });
  ctx.setDefaultTimeout(20000);
  const tv = await ctx.newPage(),
    op = await ctx.newPage(),
    errors = [];
  for (const p of [tv, op]) p.on("pageerror", (e) => errors.push(e.message));
  let connections = 0;
  const frames = [];
  tv.on("websocket", (ws) => {
    if (ws.url().includes("/ws/v1/events")) {
      connections++;
      ws.on("framereceived", ({ payload }) => frames.push(JSON.parse(payload)));
    }
  });
  const post = async (path, data) => {
    const r = await ctx.request.post(base + "/api/v1/demo/" + path, { data });
    assert.equal(r.status(), 200, await r.text());
    return r.json();
  };
  const snapshot = async () =>
    (await ctx.request.get(base + "/api/v1/state/snapshot")).json();
  const shot = async (name, page = tv) => {
    await page.evaluate(() => document.fonts.ready);
    await page.screenshot({ path: out + name + ".png" });
  };
  const expect = async (selector, text) =>
    tv.locator(selector).filter({ hasText: text }).first().waitFor();
  const reset = async () => {
    await post("reset");
    await tv.locator(".chat-empty").waitFor();
    await expect(".action h1", "Waiting for customer");
  };
  const check = async (name) => {
    const bad = await tv.evaluate(() => {
      const q = (s) => document.querySelector(s),
        r = (s) => q(s).getBoundingClientRect();
      const issues = [];
      for (const n of document.querySelectorAll(
        ".canvas,.vision,.panelHead,.brain,.phase,.phase-name,.phase-content,.order,.line,.route,.heard,.journey,.execution,.action,.action h1,.fulfill,.units,.units>div,.system-bar,.conversation,.bubble,.voice-state,.message-meta",
      )) {
        if (
          n.scrollWidth > n.clientWidth + 2 ||
          n.scrollHeight > n.clientHeight + 2
        )
          issues.push([
            n.className,
            n.scrollHeight,
            n.clientHeight,
            n.scrollWidth,
            n.clientWidth,
          ]);
      }
      if (
        document.documentElement.scrollHeight > innerHeight ||
        document.documentElement.scrollWidth > innerWidth
      )
        issues.push("page scroll");
      if (
        r(".execution").top <= r(".vision").bottom ||
        r(".vision").right >= r(".brain").left ||
        r(".brain").bottom >= r(".conversation").top ||
        r(".system-bar").bottom > innerHeight
      )
        issues.push("overlap");
      const ref = {
        1920: [59, 191, 1146.61, 584.17],
        2560: [78.33, 254.33, 1529.5, 779.55],
        3840: [117, 381, 2295.23, 1170.33],
      };
      const rect = r(".optics");
      if (
        [rect.x, rect.y, rect.width, rect.height].some(
          (v, i) => Math.abs(v - ref[innerWidth][i]) > 0.5,
        )
      )
        issues.push("camera");
      if (
        /undefined|NaN|\[object Object\]|RESULT_VERIFIED|结果已验证/.test(
          document.body.innerText,
        )
      )
        issues.push("wrong value");
      return issues;
    });
    assert.deepEqual(bad, [], name + JSON.stringify(bad));
  };
  await post("reset");
  await Promise.all([op.goto(base + "/operator"), tv.goto(base + "/display")]);
  await tv.locator(".brain").waitFor();
  await op.locator("nav button").nth(1).click();
  const flows = op.locator("[name=flow]");
  assert.equal(await flows.locator("option").count(), 8);
  await shot("operator", op);
  await check("idle");
  await shot("idle");
  await op.locator("input[type=range]").press("Home");
  for (const id of ["A", "B", "C", "D", "E", "F", "G", "H"]) {
    await reset();
    if (id === "A") {
      await flows.selectOption("A");
      await op.locator("[name=start-flow]").click();
    } else
      await post("intelligence", {
        scenario: id,
        interval: id === "B" ? 0.65 : 0.15,
      });
    if (id === "B") {
      await tv.waitForFunction(
        () =>
          document.querySelector(".voice-state")?.dataset.state === "SPEAKING",
      );
      await shot("B-speaking");
      await expect(".action h1", "PLACING ITEM IN BASKET");
      await check("active");
      await shot("B-placing");
    }
    const headline =
      {
        E: "Unable to understand order",
        F: "Task interrupted",
        G: "Verification failed",
      }[id] || "TASK COMPLETED";
    await expect(".action h1", headline);
    const s = await snapshot(),
      tr = s.trace;
    assert.equal(tr.scenario, id);
    assert.equal(tr.task_id, s.order.task_id);
    assert.equal(
      await tv.locator(".brain").getAttribute("data-turn"),
      tr.turn_id,
    );
    assert.equal(
      await tv.locator(".execution").getAttribute("data-task"),
      tr.task_id,
    );
    assert.equal(await tv.locator(".phase").count(), 6);
    assert.equal(await tv.locator(".language-io").count(), 0);
    const messages = s.conversation.messages;
    assert(messages.every((m, i) => m.role === (i % 2 ? "assistant" : "user")));
    assert(
      messages.every(
        (m, i) =>
          !i ||
          Date.parse(m.timestamp) >= Date.parse(messages[i - 1].timestamp),
      ),
    );
    assert(messages.every((m) => m.task_id === tr.task_id && m.mock));
    assert.deepEqual(
      await tv.locator(".speech-text").allTextContents(),
      messages.map((m) => m.content),
    );
    assert.equal(
      await tv.locator(".utterance").count(),
      id === "H" ? 4 : id === "E" ? 1 : 2,
    );
    assert.equal(
      await tv.locator(".route [data-step]").count(),
      id === "E" ? 0 : ["C", "F", "G"].includes(id) ? 3 : 5,
    );
    if (id === "H") {
      assert.equal(new Set(messages.map((m) => m.turn_id)).size, 2);
      assert.equal(messages[2].turn_id, tr.turn_id);
      assert.equal(messages[3].turn_id, tr.turn_id);
    }
    if (id === "E") assert(!tr.plan && !tr.decision && !tr.robot && !tr.intent);
    if (id === "F")
      assert(
        tr.robot.status === "FAILED" && tr.checks.PICK.result === "FAILED",
      );
    if (id === "G") {
      assert.equal(tr.result, "FAILED");
      assert.equal(tr.robot.status, "ACTION_COMPLETED");
      await expect(".delivery", "验证失败");
      await expect(".motion-state", "动作已完成");
    }
    if ("EFG".includes(id)) assert(!s.delivered && !s.completed);
    else
      assert(
        s.delivered &&
          s.completed === tr.intent.total &&
          tr.result === "MOCK_PASS",
      );
    await check(id);
    await shot(id);
    console.log("PASS", id, s.status, s.completed, messages.length);
    if (id === "B") {
      const original = s.conversation.messages.map((m) => m.content);
      for (const width of [1920, 2560, 3840]) {
        await tv.setViewportSize(size(width));
        for (const lang of ["zh-CN", "en-US", "bilingual"]) {
          await op
            .locator("[data-language-for=displayLang]")
            .selectOption(lang);
          await tv.locator('html[data-language="' + lang + '"]').waitFor();
          await tv.evaluate(() => document.fonts.ready);
          await check(width + lang);
          assert.deepEqual(
            await tv.locator(".speech-text").allTextContents(),
            original,
          );
          await shot("B-" + width + "-" + lang);
        }
      }
      await tv.setViewportSize(size(1920));
      assert.equal((await snapshot()).sequence, s.sequence);
      await tv.reload();
      await expect(".action h1", "TASK COMPLETED");
      assert.deepEqual((await snapshot()).trace, tr);
      console.log("PASS 9 layouts, no language writes, reload");
    }
  }
  await reset();
  const n = connections;
  const started = await post("scenarios/multi", {
    interval: 0.19,
    failure: "websocket",
  });
  await tv.locator(".voice-state[data-state=RECONNECTING]").waitFor();
  await expect(".brain .panelHead", "STALE");
  await shot("stale");
  const frozen = await snapshot();
  await expect(".action p", "等待恢复");
  assert.equal(connections, n + 1);
  assert.deepEqual((await snapshot()).trace, frozen.trace);
  assert.equal(frozen.trace.robot.status, "PAUSED");
  await shot("reconnected");
  await post("resume");
  await expect(".action h1", "TASK COMPLETED");
  const done = await snapshot();
  assert.equal(done.order.task_id, started.order.task_id);
  assert.equal(done.completed, 3);
  assert.equal(done.trace.robot.step, 13);
  await reset();
  const send = (data) => post("conversation/events", data);
  await send({
    turn_id: "U",
    message_id: "U1",
    transcript: "请稍等。",
    detected_language: "zh-CN",
    status: "FINAL",
  });
  const reply = {
    turn_id: "U",
    message_id: "R1",
    response_text: "Take your time.",
    output_language: "en-US",
  };
  for (const phase of ["READY", "SPEAKING", "FAILED"]) {
    await send({ ...reply, tts_status: phase });
    await tv.locator('.assistant[data-status="' + phase + '"]').waitFor();
  }
  await expect(".channel-phase", "播报失败");
  await shot("tts-failed");
  assert.equal(new Set(frames.map((f) => f.event_id)).size, frames.length);
  assert(frames.every((f, i) => !i || f.sequence > frames[i - 1].sequence));
  for (const type of [
    "CONVERSATION_MESSAGE_UPDATED",
    "AI_STAGE_UPDATED",
    "INTENT_PARSED",
    "DECISION_SUMMARY_CREATED",
    "TASK_PLAN_CREATED",
    "TASK_PLAN_UPDATED",
    "ROBOT_ACTION_STARTED",
    "ROBOT_ACTION_FEEDBACK",
    "ROBOT_ACTION_COMPLETED",
    "ROBOT_ACTION_FAILED",
    "VERIFICATION_RESULT",
  ]) {
    const row = frames.find(
      (f) => f.event_type === type && f.task_id && f.turn_id,
    );
    assert(row && row.mode === "MOCK" && row.schema_version === "1.0", type);
  }
  assert.deepEqual(errors, []);
  console.log("PASS recovery, TTS failure, ordered stream", frames.length);
  await reset();
} finally {
  await browser.close();
}
