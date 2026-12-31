import { chromium } from "playwright";
import assert from "node:assert/strict";
import { mkdirSync } from "node:fs";
const base = "http://127.0.0.1:8766";
const b = await chromium.launch({ channel: "chrome" });
try {
  const ctx = await b.newContext({ viewport: { width: 1920, height: 1080 } });
  await ctx.routeWebSocket("ws://127.0.0.1:18104/**", (s) => s.close());
  await ctx.route("**/api/v1/halo/speak", (r) => r.fulfill({ status: 503 }));
  const errors = [];
  const op = await ctx.newPage(),
    tv = await ctx.newPage();
  for (const p of [op, tv]) p.on("pageerror", (e) => errors.push(e.message));
  await op.goto(base + "/operator?halo");
  await tv.goto(base + "/display?halo");
  await op.locator(".integration textarea").waitFor();
  assert.equal(op.url(), base + "/operator");
  assert.equal(tv.url(), base + "/display");
  await op.locator(".g1grid button").nth(1).click();
  await tv.waitForFunction(
    () => document.querySelectorAll(".g1grid button[hidden]").length === 2,
  );
  await op.locator(".videobar button").first().click();
  await op.locator(".integration select").selectOption("mock");
  await op.locator(".integration textarea").fill("一个蓝色小牛和一个黄色小鸡");
  await op.locator(".integration button").filter({ hasText: "提交" }).click();
  await op
    .locator(".integration button")
    .filter({ hasText: "确认任务" })
    .click();
  await tv.getByText("4 / 4", { exact: true }).waitFor();
  await tv.reload();
  await tv.getByText("4 / 4", { exact: true }).waitFor();
  mkdirSync("../docs/unified", { recursive: true });
  for (const [name, p] of [
    ["operator", op],
    ["display", tv],
  ]) {
    for (const width of [1920, 2560, 3840]) {
      await p.setViewportSize({ width, height: (width * 9) / 16 });
      await p.waitForTimeout(250);
      assert(
        await p.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth + 1,
        ),
      );
      if (width === 1920)
        await p.screenshot({
          path: "../docs/unified/" + name + ".png",
          fullPage: true,
        });
    }
  }
  await op.getByText("演示订单", { exact: true }).click();
  await tv.locator(".predictRows").waitFor({ state: "detached" });
  assert.deepEqual(errors, []);
  console.log(
    "PASS unified routes, camera selection, mock confirmation, progress, reload, 3 widths, back to demo. Camera and TTS offline by design.",
  );
} finally {
  await b.close();
}
