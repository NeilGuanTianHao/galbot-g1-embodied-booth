import { chromium } from "playwright";
import { mkdirSync } from "node:fs";
import assert from "node:assert/strict";
const base = "http://127.0.0.1:8766";
const out = "../docs/screenshots-v1.1/";
mkdirSync(out, { recursive: true });
const browser = await chromium.launch({
  channel: process.platform === "win32" ? "chrome" : undefined,
});
const modes = ["bilingual", "zh-CN", "en-US"];
const sizes = [1920, 2560, 3840];
const problems = [],
  writes = [];
try {
  const ctx = await browser.newContext({
    viewport: { width: 1920, height: 1080 },
    reducedMotion: "reduce",
  });
  const tv = await ctx.newPage(),
    op = await ctx.newPage();
  const snap = async () =>
    (await ctx.request.get(base + "/api/v1/state/snapshot")).json();
  const post = async (path, data) => {
    const res = await ctx.request.post(base + "/api/v1/demo/" + path, { data });
    assert.equal(res.status(), 200, await res.text());
    return res.json();
  };
  const visit = async (i) => op.locator("nav button").nth(i).click();
  const shot = async (page, name) => {
    await page.evaluate(() => document.fonts.ready);
    await page.screenshot({ path: out + name + ".png" });
  };
  const choose = async (page, lang) => {
    const field = page === tv ? "displayLang" : "operatorLang";
    await op.locator("[data-language-for=" + field + "]").selectOption(lang);
    await page.locator('html[data-language="' + lang + '"]').waitFor();
  };
  const expectText = async (page, selector, text) =>
    page.locator(selector).filter({ hasText: text }).first().waitFor();
  const ready = async () =>
    Promise.all([tv.locator(".canvas").waitFor(), op.locator("nav").waitFor()]);
  const check = async (page, tag) => {
    const errors = await page.evaluate(async (tv) => {
      await document.fonts.ready;
      const q = (s) => document.querySelector(s);
      const selectors = tv
        ? ".canvas,header,.panelHead,.action,.action h1,.mission,.order,.delivery,.fulfill,.counts,.line,footer,.telemetry,.caption,.milestones,.optics"
        : ".workspace,header,aside,button,.row,.langPicker,.summary,.services>div,.table table,td,th,article,dialog[open],.notice";
      const bad = [...document.querySelectorAll(selectors)]
        .filter(
          (e) =>
            e.clientWidth > 0 &&
            (e.scrollWidth > e.clientWidth + 2 ||
              (tv && e.scrollHeight > e.clientHeight + 2)),
        )
        .map((e) => [
          e.tagName,
          e.className,
          e.clientWidth,
          e.scrollWidth,
          e.clientHeight,
          e.scrollHeight,
        ]);
      if (
        document.documentElement.scrollWidth > innerWidth ||
        (tv && document.documentElement.scrollHeight > innerHeight)
      )
        bad.push("viewport");
      if (tv) {
        const lines = [...document.querySelectorAll(".line")];
        if (
          lines.length &&
          lines.at(-1).getBoundingClientRect().bottom >
            q(".fulfill").getBoundingClientRect().top
        )
          bad.push("overlap");
        if (
          parseFloat(getComputedStyle(q("h1")).fontSize) <
          (innerWidth / 1920) * 27
        )
          bad.push("action size");
        if (!document.fonts.check('18px "Inter Variable"')) bad.push("Inter");
      } else if (
        q(".table") &&
        q(".table").scrollWidth > q(".table").clientWidth + 1
      )
        bad.push("table");
      if (/undefined|NaN|\[object Object\]/.test(document.body.innerText))
        bad.push("missing");
      return bad;
    }, page === tv);
    if (errors.length) {
      console.log(tag, errors.slice(0, 3));
      problems.push([tag, errors.slice(0, 3)]);
    }
  };
  for (const page of [tv, op]) {
    page.setDefaultTimeout(16000);
    page.on("pageerror", (e) => problems.push(String(e)));
    page.on("console", (m) => {
      if (m.type() === "error") problems.push(m.text());
    });
    page.on("request", (r) => {
      if (["POST", "PUT", "PATCH", "DELETE"].includes(r.method()))
        writes.push(r.url());
    });
  }
  await post("reset");
  await Promise.all([op.goto(base + "/operator"), tv.goto(base + "/display")]);
  await ready();
  const attr = (page) => page.locator("html").getAttribute("data-language");
  assert.equal(await attr(tv), "bilingual");
  assert.equal(await attr(op), "zh-CN");
  await expectText(op, "h1", "运行概览");
  await tv.keyboard.press("l");
  await expectText(tv, ".optics", "摄像头尚未配置");
  await tv.locator('html[data-language="zh-CN"]').waitFor();
  assert.equal(await attr(op), "zh-CN");
  await choose(op, "en-US");
  await choose(tv, "bilingual");
  await Promise.all([op.reload(), tv.reload()]);
  await ready();
  assert.equal(await attr(tv), "bilingual");
  assert.equal(await attr(op), "en-US");
  console.log("PASS defaults, keyboard and independent persistence");
  const status = await snap();
  const original = status.items[0];
  const name = "Cloud Bear",
    zh = "云朵小熊";
  await visit(2);
  const input = (k) => op.locator("[name=" + k + "]").first();
  const save = async () => {
    const response = op.waitForResponse((r) => r.request().method() === "PUT");
    await op.locator("form button").first().click();
    assert.equal((await response).status(), 200);
  };
  await input("name_en").fill("");
  await op.locator("form button").first().click();
  await expectText(op, "[role=alert]", "Enter both product names.");
  await choose(op, "zh-CN");
  await expectText(op, "[role=alert]", "请填写商品的中英文名称。");
  await choose(op, "en-US");
  await input("name_en").fill(name);
  await choose(op, "zh-CN");
  assert.equal(await input("name_en").inputValue(), name);
  await save();
  assert.equal((await snap()).items[0].name_zh, original.name_zh);
  await input("name_zh").fill(zh);
  await save();
  assert.equal((await snap()).items[0].name_en, name);
  assert.deepEqual(
    (await snap()).items.map((i) => [i.item_id, i.tray_id]),
    [
      ["ITEM_01", "TRAY_01"],
      ["ITEM_02", "TRAY_02"],
      ["ITEM_03", "TRAY_03"],
    ],
  );
  await visit(0);
  writes.length = 0;
  const items = [1, 2, 3].map((n) => ({ item_id: "ITEM_0" + n, quantity: 1 }));
  const session = await post("orders", { interval: 0.65, items });
  await expectText(tv, ".action h1", "PICKING FROM TRAY");
  const raw = (await snap()).request;
  assert.ok(raw.includes(zh));
  for (const lang of modes) {
    const prev = await attr(op);
    await choose(tv, lang);
    assert.equal(await attr(op), prev);
    await choose(op, lang);
    assert.equal(await attr(tv), lang);
    const item = await tv.locator(".line").first().textContent();
    assert.equal(item.includes(name), lang !== "zh-CN");
    assert.equal(item.includes(zh), lang !== "en-US");
    assert.equal(await tv.locator("bdi").innerText(), "“" + raw + "”");
    const live = await snap();
    assert.equal(live.order.task_id, session.order.task_id);
    assert.equal(live.status, "RUNNING");
    await check(tv, lang + " active");
    await tv.waitForTimeout(180);
    await shot(tv, "active-" + lang);
  }
  await choose(tv, "bilingual");
  await expectText(tv, ".action h1", "RETURNING TO PICKUP POSITION");
  await check(tv, "long action");
  await choose(op, "zh-CN");
  await tv.reload();
  await tv.locator(".line").first().waitFor();
  assert.equal((await snap()).order.task_id, session.order.task_id);
  await expectText(tv, ".action h1", "TASK COMPLETED");
  assert.equal((await snap()).completed, 3);
  assert.deepEqual(writes, []);
  console.log(
    "PASS independent product names, ASR, live language switches without writes or reset",
  );
  const cdp = await ctx.newCDPSession(tv);
  await cdp.send("DOM.enable");
  await cdp.send("CSS.enable");
  const { root } = await cdp.send("DOM.getDocument");
  const { nodeId } = await cdp.send("DOM.querySelector", {
    nodeId: root.nodeId,
    selector: ".action p",
  });
  const { fonts } = await cdp.send("CSS.getPlatformFontsForNode", { nodeId });
  console.log("Chinese font", fonts);
  assert.ok(fonts.some((f) => f.glyphCount > 0));
  const frozen = await snap();
  for (const width of sizes) {
    const size = { width, height: (width * 9) / 16 };
    await Promise.all([op.setViewportSize(size), tv.setViewportSize(size)]);
    for (const lang of modes) {
      await choose(tv, lang);
      await choose(op, lang);
      await visit(0);
      await check(tv, lang + width);
      await check(op, "dashboard" + lang + width);
      await shot(tv, "display-" + lang + "-" + width);
      await shot(op, "operator-" + lang + "-" + width);
      for (const page of [1, 2, 3, 4, 5]) {
        await visit(page);
        if (page === 4) {
          await op.locator("tbody tr").first().waitFor();
          if (width === 1920) await shot(op, "events-" + lang);
        }
        await check(op, "panel" + page + lang + width);
      }
      console.log("Checked", lang, width);
    }
  }
  assert.deepEqual(writes, []);
  assert.equal((await snap()).sequence, frozen.sequence);
  await visit(3);
  await input("clear").check();
  await op.locator("form button").first().click();
  await expectText(op, "dialog", "Remove the stored endpoint?");
  await op.locator("dialog button").first().click();
  assert.deepEqual(writes, []);
  await visit(2);
  await input("name_en").fill("W".repeat(30));
  await input("name_zh").fill("长名称测试".repeat(3));
  await save();
  await post("orders", { interval: 0.22, items, failure: "place" });
  await expectText(tv, ".action h1", "Task interrupted");
  const stopped = await snap();
  assert.equal(stopped.completed, 1);
  for (const lang of modes) {
    await choose(tv, lang);
    await tv.setViewportSize({ width: 1920, height: 1080 });
    await check(tv, "long product " + lang);
  }
  assert.equal((await snap()).sequence, stopped.sequence);
  await input("name_en").fill("Toy 01");
  await input("name_zh").fill("玩偶 01");
  await save();
  await post("reset");
  assert.deepEqual(problems, []);
  console.log(
    "PASS 3 languages × 3 viewports × 2 pages, 6 panels, long names, fault retention, translated dialog",
  );
} finally {
  await browser.close();
}
