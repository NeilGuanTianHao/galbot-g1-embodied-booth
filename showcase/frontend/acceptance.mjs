import { chromium } from "playwright";
import { mkdirSync } from "node:fs";
import assert from "node:assert/strict";
const base = "http://127.0.0.1:8766";
const out = "../docs/screenshots-v1.1/regression/";
mkdirSync(out, { recursive: true });
const browser = await chromium.launch({
  channel: process.platform === "win32" ? "chrome" : undefined,
});
const errors = [];
try {
  const ctx = await browser.newContext({
    viewport: { width: 1920, height: 1080 },
    reducedMotion: "reduce",
  });
  const tv = await ctx.newPage(),
    op = await ctx.newPage();
  for (const p of [tv, op]) {
    p.setDefaultTimeout(12000);
    p.on("pageerror", (e) => errors.push(String(e)));
    p.on("console", (m) => {
      if (m.type() === "error") errors.push(m.text());
    });
  }
  const post = async (path, data) => {
    const r = await ctx.request.post(base + "/api/v1/demo/" + path, { data });
    assert.equal(r.status(), 200, await r.text());
    return r.json();
  };
  const snap = async () =>
    (await ctx.request.get(base + "/api/v1/state/snapshot")).json();
  const wait = async (text) =>
    tv.getByText(text, { exact: true }).first().waitFor();
  const shot = async (name, p = tv) => {
    await p.evaluate(() => document.fonts.ready);
    await p.waitForTimeout(320);
    await p.screenshot({ path: out + name + ".png" });
    console.log(name, await p.title());
  };
  async function layout() {
    const bad = await tv.evaluate(() => {
      const v = (e) => e.getBoundingClientRect();
      const q = (s) => document.querySelector(s);
      const errors = [
        ...document.querySelectorAll(
          ".canvas, .mission, .panelHead, h1, .line, .delivery, .action, .order, .fulfill, header, footer",
        ),
      ]
        .filter(
          (e) =>
            e.scrollWidth > e.clientWidth + 2 ||
            e.scrollHeight > e.clientHeight + 2,
        )
        .map((e) => [e.className, e.tagName, e.scrollHeight, e.clientHeight]);
      if (
        document.documentElement.scrollHeight > innerHeight ||
        document.documentElement.scrollWidth > innerWidth
      )
        errors.push("scroll");
      if (
        q(".line") &&
        v([...document.querySelectorAll(".line")].at(-1)).bottom >
          v(q(".fulfill")).top
      )
        errors.push("overlap");
      return errors;
    });
    console.log("Layout", tv.viewportSize(), bad);
    assert.deepEqual(bad, []);
  }
  await post("reset");
  await tv.goto(base + "/display");
  await wait("CAMERA NOT CONFIGURED");
  await wait("Waiting for customer");
  await op.setViewportSize({ width: 1440, height: 900 });
  await op.goto(base + "/operator");
  await op.locator('[data-language-for="operatorLang"]').selectOption("en-US");
  await op.getByText("MOCK SIMULATOR READY").waitFor();
  await shot("public-display");
  await shot("operator-console", op);
  await layout();
  const click = async (text) =>
    op.getByRole("button", { name: text, exact: true }).first().click();
  await click("Demo Manager");
  await op.locator("input[type=range]").press("Home");
  for (let i = 0; i < 6; i++)
    await op.locator("input[type=range]").press("ArrowRight");
  await shot("demo-manager", op);
  await click("Single item demo");
  await wait("PICKING FROM TRAY");
  // Capture the count at PICK, before PNG encoding can span a transition to MOVE.
  assert.equal(await tv.locator(".milestones .reached").count(), 2);
  await shot("single-item");
  await layout();
  await wait("TASK COMPLETED");
  assert.equal((await snap()).completed, 1);
  await post("orders", {
    interval: 0.75,
    items: [3, 1, 2].map((n) => ({ item_id: "ITEM_0" + n, quantity: 1 })),
  });
  await wait("PLACING ITEM IN BASKET");
  await tv.reload();
  await tv.locator(".delivery").filter({ hasText: "Large basket" }).waitFor();
  await wait("1 / 3");
  await wait("PICKING FROM TRAY");
  await shot("multi-item");
  for (const width of [1920, 2560, 3840]) {
    await tv.setViewportSize({ width, height: (width * 9) / 16 });
    await layout();
    if (width === 3840) await shot("display-4k");
  }
  await tv.setViewportSize({ width: 1920, height: 1080 });
  await wait("TASK COMPLETED");
  await shot("completed");
  assert.equal((await snap()).delivered, true);
  await post("scenarios/multi", { interval: 0.15, failure: "place" });
  await wait("Task interrupted");
  await shot("interrupted");
  assert.equal((await snap()).completed, 1);
  await click("Resume");
  await wait("TASK COMPLETED");
  assert.equal((await snap()).completed, 3);
  await post("scenarios/single", { interval: 0.12, failure: "websocket" });
  await wait("Reconnecting");
  await op.getByText("Resume", { exact: true }).waitFor();
  await tv.waitForFunction(() =>
    document.querySelector(".action p")?.textContent.includes("等待恢复"),
  );
  await click("Resume");
  await wait("TASK COMPLETED");
  await click("Camera Manager");
  await op.getByRole("button", { name: "Show on display" }).first().click();
  await tv.getByText(/LEFT ARM CAMERA/).waitFor();
  await op.getByRole("button", { name: "Show on display" }).first().click();
  await tv.getByText(/STEREO VISION/).waitFor();
  await click("Item Manager");
  const name = op.locator("[name=name_en]").first();
  for (const label of ["W".repeat(30), "Demo bear", "Toy 01"]) {
    await name.fill(label);
    await click("Save changes");
    await wait(label);
    await layout();
  }
  await click("Demo Manager");
  await op.locator("input[type=range]").press("Home");
  await op.getByLabel("Quantity 0").fill("2");
  await click("Add item");
  await op.getByLabel("Item 1", { exact: true }).selectOption("ITEM_03");
  await click("Start order");
  await wait("Toy 03");
  assert.equal((await snap()).order.total_quantity, 3);
  await click("Stop demo");
  await wait("Task cancelled");
  await click("Reset demo");
  await wait("Waiting for customer");
  for (const [fault, text] of Object.entries({
    audio: "Audio service offline",
    parse: "Unable to understand order",
    safety: "SAFETY STOP",
    robot: "Robot offline",
    camera: "CAMERA OFFLINE",
  })) {
    await post("scenarios/single", { interval: 0.12, failure: fault });
    await wait(text);
    await layout();
    if (fault === "camera") {
      await wait("TASK COMPLETED");
      await wait("CAMERA NOT CONFIGURED");
    }
    await post("reset");
  }
  await click("Event Monitor");
  await op.getByRole("combobox", { name: "Scope" }).selectOption("Failures");
  await op
    .locator("tbody")
    .getByText(/PLACE_FAILED/)
    .first()
    .waitFor();
  await click("System Monitor");
  await op
    .getByText(/Disconnected/)
    .first()
    .waitFor();
  await post("reset");
  await wait("Waiting for customer");
  assert.deepEqual(errors, []);
  console.log(
    "PASS · dual screen / refresh / reconnect / config / failure / recovery",
  );
} finally {
  await browser.close();
}
