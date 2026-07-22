// Optional smoke test for the running local demo with its seven sample files enabled.
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const { chromium } = require("playwright-core");

async function main() {
  const port = Number(process.env.PORT || 7860);
  const browser = await chromium.launch({
    executablePath: process.env.BROWSER_PATH,
    headless: true,
    args: ["--no-first-run", "--no-default-browser-check", "--disable-component-update"],
  });
  try {
    const base = "http://127.0.0.1:" + port;
    const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
    const errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    page.setDefaultTimeout(15000);
    const capture = async (name) => {
      if (!process.env.SCREENSHOTS) return;
      await fs.mkdir(process.env.SCREENSHOTS, { recursive: true });
      await page.mouse.move(1, 1);
      await page.evaluate(() =>
        Promise.all(
          document
            .getAnimations()
            .filter((a) => Number.isFinite(a.effect?.getComputedTiming().endTime))
            .map((a) => a.finished.catch(() => {})),
        ),
      );
      await page.screenshot({
        path: process.env.SCREENSHOTS + "/" + name + ".png",
        fullPage: true,
        animations: "disabled",
      });
    };
    const fits = async (width) => {
      await page.setViewportSize({ width, height: 900 });
      assert.ok(
        await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth),
        "Page should fit at " + width + "px",
      );
    };
    const click = async (selector) => page.locator(selector).click();
    const visible = async (selector) => page.locator(selector).waitFor({ state: "visible" });
    const download = async (selector) => {
      const event = page.waitForEvent("download");
      await click(selector);
      return fs.readFile(await (await event).path(), "utf8");
    };
    await page.goto(base);
    await visible("#scored");
    await page.evaluate(() => document.fonts.ready);
    const health = await (await page.request.get(base + "/health")).json();
    assert.equal(health.samples.length, 7);
    const report = JSON.parse(await download("#download"));
    assert.equal(report.result.class, report.result.candidates[0]);
    assert.ok(!report.url);
    assert.equal(Object.keys(report.result.heatmaps).length, report.model.num_classes);
    assert.deepEqual(report.result.heatmap, report.result.heatmaps[report.result.class]);
    await capture("analysis");
    await fits(390);
    await capture("analysis-mobile");
    await fits(1440);
    await click("#split");
    await visible("#divider");
    const divider = page.locator("#divider");
    await divider.press("ArrowRight");
    assert.equal(await divider.getAttribute("aria-valuenow"), "55");
    const stage = await page.locator("#stage").boundingBox();
    await page.mouse.move(stage.x + stage.width * 0.55, stage.y + stage.height * 0.5);
    await page.mouse.down();
    await page.mouse.move(stage.x + stage.width * 0.66, stage.y + stage.height * 0.5);
    await page.mouse.up();
    assert.equal(await divider.getAttribute("aria-valuenow"), "66");
    await click("#plus");
    await page.mouse.move(stage.x + stage.width * 0.3, stage.y + stage.height * 0.7);
    await page.mouse.down();
    await page.mouse.move(stage.x + stage.width * 0.36, stage.y + stage.height * 0.7);
    await page.mouse.up();
    const offset = await page.evaluate(() => {
      const bounds = document.querySelector("#map").getBoundingClientRect();
      const clip = parseFloat(document.querySelector("#map").style.clipPath.split(" ")[1]);
      const handle = document.querySelector("#divider").getBoundingClientRect();
      return Math.abs(bounds.right - (bounds.width * clip) / 100 - (handle.left + handle.width / 2));
    });
    assert.ok(offset < 1.5, "Split must track the divider during pan and zoom. Offset " + offset);
    await page.locator("#opacity").press("End");
    assert.equal(await page.locator("#opacity-value").textContent(), "100%");
    await click("#reset");
    await capture("split");
    const available = page.locator("#scores button");
    assert.ok(await available.count());
    await available.last().click();
    assert.equal(
      await page.locator("#cam-class").inputValue(),
      await available.last().getAttribute("data-label"),
    );
    assert.equal(await page.locator("#split").getAttribute("aria-pressed"), "true");
    await click("#expand");
    await page.keyboard.press("Escape");
    await click("#original");
    for (const width of [1280, 1024, 915, 768, 390, 320]) await fits(width);
    await fits(1440);
    await click("#examples button:nth-child(2)");
    await visible("#scored");
    await click('nav a[href="#history"]');
    await visible("#entries button:nth-child(2)");
    assert.equal(await page.locator("#entries button").count(), 2);
    await capture("history");
    const outgoing = [];
    const logUploads = (request) => {
      if (request.method() === "POST") outgoing.push(request.url());
    };
    page.on("request", logUploads);
    await click("#compare-link");
    await visible("#pair-workspace");
    assert.equal(await page.locator("#pair-images img").count(), 2);
    const original = await page.locator("#pair-images img").first().getAttribute("src");
    const before = await page.locator("#pair-table strong").allTextContents();
    await click("#swap");
    const after = await page.locator("#pair-table strong").allTextContents();
    assert.notEqual(await page.locator("#pair-images img").first().getAttribute("src"), original);
    assert.ok(
      before.every((val, i) => Number(val.replace("−", "-")) + Number(after[i].replace("−", "-")) === 0),
    );
    await capture("pair");
    if (await page.locator("#pair-maps").isEnabled()) {
      await click("#pair-maps");
      assert.equal(await page.locator("#pair-images canvas:visible").count(), 2);
    }
    await page.locator("#pair-zoom").press("ArrowRight");
    assert.equal(await page.locator("#pair-scale").textContent(), "125%");
    for (const w of [1024, 768, 390, 320]) await fits(w);
    await fits(1440);
    assert.deepEqual(outgoing, []);
    page.off("request", logUploads);
    await click('nav a[href="#batch"]');
    await click("#batch-samples");
    await visible("#batch-export:enabled");
    assert.equal(await page.locator("button.batch-row").count(), 7);
    await capture("batch");
    await fits(390);
    await capture("batch-mobile");
    await fits(1440);
    await click('[data-filter="flagged"]');
    assert.equal(await page.locator("button.batch-row").count(), await page.locator(".marked").count());
    await click('[data-filter="all"]');
    await page.selectOption("#batch-label", report.result.class);
    assert.ok((await page.locator("button.batch-row").count()) >= 1);
    await page.selectOption("#batch-label", "");
    for (const width of [1200, 970, 901, 768, 540, 390, 320]) await fits(width);
    await fits(1440);
    await click("#batch-clear");
    const image = await (await page.request.get(base + "/samples/" + health.samples[0])).body();
    const good = { name: '=unsafe,"csv".jpg', mimeType: "image/jpeg", buffer: image };
    const broken = { name: "broken.png", mimeType: "image/png", buffer: Buffer.from("bad") };
    await page.setInputFiles("#batch-file", [good, broken, good, ...Array(6).fill(good)]);
    await visible("#batch-export:enabled");
    assert.equal(await page.locator("button.batch-row").count(), 8);
    await click('[data-filter="failed"]');
    assert.equal(await page.locator(".batch-error").count(), 1);
    const csv = await download("#batch-export");
    assert.equal(csv.split("\r\n").length, 10);
    assert.ok(csv.includes(`"'=unsafe,""csv"".jpg"`));
    assert.ok(csv.split("\r\n")[2].includes("broken.png"));
    await page.setInputFiles("#batch-file", Array(51).fill(broken));
    await visible("#batch-notice");
    await click("#batch-clear");
    await click('nav a[href="#model"]');
    await visible("#reference-label");
    for (const [i, stats] of Object.values(report.model.evaluation.per_class).entries()) {
      const cells = page.locator(".class-metrics tr").nth(i + 1).locator("td");
      assert.equal(await cells.nth(1).textContent(), stats.true_positives + " / " + stats.support);
      assert.equal(Number(await cells.nth(2).textContent()), stats.false_negatives);
      assert.equal(Number(await cells.nth(3).textContent()), stats.false_positives);
    }
    await capture("model");
    await fits(320);
    assert.ok(
      await page.locator(".class-metrics").evaluate((node) => node.scrollWidth <= node.clientWidth),
    );
    await fits(390);
    await capture("model-mobile");
    await fits(1440);
    if (report.model.review_policy) {
      await click("#cutoffs summary");
      assert.equal(await page.locator("#cutoffs tr").count(), report.model.num_classes + 1);
      const stats = report.model.evaluation.per_class[report.model.classes[0]];
      if (stats.candidate_count !== undefined) {
        const first = page.locator("#cutoffs tr").nth(1);
        assert.equal(
          Number(await first.locator("td").last().textContent()),
          stats.candidate_count - stats.included,
        );
      }
    }
    await click("#matrix summary");
    const matrix = report.model.evaluation.confusion_matrix;
    const cells = page.locator("#matrix td");
    assert.deepEqual((await cells.allTextContents()).map(Number), matrix.flat());
    await click("#show-percent");
    assert.ok((await cells.first().textContent()).endsWith("%"));
    await page.locator("#matrix th button").last().click();
    assert.equal(await page.locator("#reference-label").inputValue(), report.model.classes.at(-1));
    await capture("matrix");
    if (report.model.evaluation.lesions) {
      await page.selectOption("#evaluation-unit", "lesion");
      assert.equal(await page.locator("#comparison, #cutoffs").count(), 0);
      await click("#matrix summary");
      const byLesion = report.model.evaluation.lesions;
      assert.deepEqual((await cells.allTextContents()).map(Number), byLesion.confusion_matrix.flat());
      assert.equal(
        byLesion.samples,
        byLesion.confusion_matrix.flat().reduce((a, b) => a + b, 0),
      );
      await click("#reliability summary");
      assert.equal(await page.locator("#reliability tr").count(), byLesion.reliability.length + 1);
      await capture("lesions");
      for (const width of [1024, 390, 320]) await fits(width);
      await page.selectOption("#evaluation-unit", "image");
      await click("#matrix summary");
      assert.deepEqual((await cells.allTextContents()).map(Number), matrix.flat());
    }
    for (const width of [1024, 915, 768, 390, 320]) await fits(width);
    await click('nav a[href="#history"]');
    await click("#clear");
    assert.equal(await page.locator("#map").getAttribute("width"), "0");
    assert.equal(await page.locator("#entries img, #scores li, #pair-images img").count(), 0);
    assert.equal(await page.locator("#photo").getAttribute("src"), null);
    await page.route("**/health", (route) =>
      route.fulfill({
        json: { status: "unhealthy", model_loaded: false, samples: [] },
      }),
    );
    outgoing.length = 0;
    page.on("request", logUploads);
    await page.goto(base + "/?offline");
    await visible("#model-name");
    assert.equal(await page.locator("#status").textContent(), "Model offline");
    await page.setInputFiles("#file", good);
    await visible("#photo");
    assert.equal(await page.locator("#message").textContent(), "No model loaded");
    await click("#model-name");
    await visible(".offline-banner");
    await visible("#matrix summary");
    assert.deepEqual(outgoing, []);
    assert.deepEqual(errors, []);
    console.log("Workspace tests passed with " + report.model.architecture);
  } finally {
    await browser.close();
  }
}
main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
