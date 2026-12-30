/**
 * End-to-end Playwright verification for YOLO-Katomaron Frontend.
 * Requires the server to be running at http://127.0.0.1:8000 (or BASE_URL env var).
 */
import { createRequire } from "node:module";
import fs from "node:fs";
import path from "node:path";

const require = createRequire(import.meta.url);
const pw = require("D:/npm/Packages/node_modules/playwright");

const BASE_URL = process.env.BASE_URL || "http://127.0.0.1:8000";
const ARTIFACT_DIR = "C:/Users/moham/.gemini/antigravity/brain/f19668d3-b436-4865-8755-3527115aee2f";
const SAMPLE_VIDEO = "f:/Studies/Project/1. Python project/YOLO-Katomaron/Video Datasets/video_sample1.mp4";
const EXEC_PATH = "C:/Users/moham/AppData/Local/ms-playwright/chromium_headless_shell-1255/chrome-headless-shell-win64/chrome-headless-shell.exe";

function assert(cond, msg) {
  if (!cond) throw new Error(`Assertion failed: ${msg}`);
}

const browser = await pw.chromium.launch({
  executablePath: fs.existsSync(EXEC_PATH) ? EXEC_PATH : undefined,
  headless: true,
});

const consoleErrors = [];
const pageErrors = [];

try {
  const page = await browser.newPage({ viewport: { width: 1366, height: 900 } });
  page.on("console", (m) => {
    if (m.type() === "error") consoleErrors.push(m.text());
  });
  page.on("pageerror", (e) => pageErrors.push(e.message));

  await page.goto(BASE_URL, { waitUntil: "networkidle" });

  // 1. Verify initial state & palette tokens
  const palette = await page.evaluate(() => {
    const cs = getComputedStyle(document.documentElement);
    return {
      blue: cs.getPropertyValue("--cinnamoroll").trim().toLowerCase(),
      white: cs.getPropertyValue("--cloud").trim().toLowerCase(),
      pink: cs.getPropertyValue("--rose").trim().toLowerCase(),
    };
  });
  assert(palette.blue === "#a9ddf5", `Expected #a9ddf5, got ${palette.blue}`);
  assert(palette.white === "#ffffff", `Expected #ffffff, got ${palette.white}`);
  assert(palette.pink === "#f39ca2", `Expected #f39ca2, got ${palette.pink}`);

  // Screenshot 1: initial idle state
  await page.screenshot({ path: path.join(ARTIFACT_DIR, "frontend_idle.png"), fullPage: true });

  // 2. Real file upload via <input type="file">
  await page.setInputFiles("#fileInput", SAMPLE_VIDEO);
  await page.waitForFunction(
    () => document.getElementById("uploadState")?.textContent?.includes("Upload complete"),
    null,
    { timeout: 30000 }
  );
  const metaText = await page.textContent("#videoMetaStrip");
  assert(metaText.includes("3840") || metaText.includes("fps"), `Missing video metadata: ${metaText}`);

  // 3. Expand config drawer briefly to verify controls render
  await page.click("#toggleConfigBtn");
  await page.waitForSelector("#cfg_match_threshold", { state: "visible" });
  await page.click("#toggleConfigBtn");

  // 4. Start real run via visitor-counter/run.py
  await page.click("#runBtn");
  await page.waitForSelector("#progressCard:not(.hidden)", { timeout: 10000 });
  await page.waitForFunction(
    () => {
      const p = document.getElementById("statusPill")?.textContent?.trim();
      return p === "Running" || p === "Completed";
    },
    null,
    { timeout: 15000 }
  );

  // Capture mid-run screenshot if still running
  const midStatus = (await page.textContent("#statusPill")).trim();
  if (midStatus === "Running") {
    await page.waitForTimeout(2500);
    await page.screenshot({ path: path.join(ARTIFACT_DIR, "frontend_running.png"), fullPage: false });
  }

  // 5. Wait for completion (real 4K video_sample1.mp4 run)
  await page.waitForFunction(
    () => {
      const p = document.getElementById("statusPill")?.textContent?.trim();
      return p === "Completed" || p === "Failed" || p === "Stopped";
    },
    null,
    { timeout: 180000 }
  );

  const finalStatus = (await page.textContent("#statusPill")).trim();
  assert(finalStatus === "Completed", `Expected Completed, got ${finalStatus}`);

  // 6. Verify final numeric outputs
  const visitors = (await page.textContent("#kpiVisitors")).trim();
  const events = (await page.textContent("#kpiEvents")).trim();
  const eventsSub = (await page.textContent("#kpiEventsSub")).trim();
  const fps = (await page.textContent("#kpiFps")).trim();
  const latency = (await page.textContent("#kpiLatency")).trim();
  const pct = (await page.textContent("#progressPct")).trim();

  console.log("Final KPIs:", { finalStatus, visitors, events, eventsSub, fps, latency, pct });
  assert(pct === "100.0%", `Expected 100.0%, got ${pct}`);
  assert(Number(visitors) > 0, `Expected visitors > 0, got ${visitors}`);
  assert(Number(events) > 0, `Expected events > 0, got ${events}`);
  assert(Number(fps) > 0, `Expected fps > 0, got ${fps}`);
  assert(latency.includes("/"), `Expected p50 / p95 latency, got ${latency}`);

  // 7. Verify all rendered face crop images loaded without error
  const imgCheck = await page.evaluate(async () => {
    const imgs = [...document.querySelectorAll("#eventsGrid img")];
    await Promise.all(
      imgs.map((img) =>
        img.complete
          ? Promise.resolve()
          : new Promise((res) => {
              img.onload = res;
              img.onerror = res;
            })
      )
    );
    return {
      total: imgs.length,
      broken: imgs.filter((i) => !i.complete || i.naturalWidth === 0).length,
    };
  });
  console.log("Crop images:", imgCheck);
  assert(imgCheck.total > 0, "Expected at least one face crop image");
  assert(imgCheck.broken === 0, `Found ${imgCheck.broken} broken crop images`);

  // 8. Expand raw JSON & logs panel for proof screenshot
  await page.click("#toggleRawBtn");
  await page.waitForSelector("#rawPanel:not(.hidden)");
  const rawMetrics = await page.textContent("#rawMetrics");
  assert(rawMetrics.includes('"fps"'), "Expected metrics.json content in raw panel");

  await page.screenshot({ path: path.join(ARTIFACT_DIR, "frontend_completed.png"), fullPage: true });

  // 9. Test filter pills
  await page.click('.filter-btn[data-filter="entry"]');
  const entryCards = await page.locator("#eventsGrid .event-card").count();
  await page.click('.filter-btn[data-filter="exit"]');
  const exitCards = await page.locator("#eventsGrid .event-card").count();
  await page.click('.filter-btn[data-filter="all"]');
  const allCards = await page.locator("#eventsGrid .event-card").count();
  console.log("Filter counts:", { entryCards, exitCards, allCards });
  assert(entryCards + exitCards === allCards, "Filter counts do not sum to All");

  // 10. Check honesty ground-truth metrics visible
  const gtCount = await page.locator(".gt-item").count();
  assert(gtCount === 5, `Expected 5 GT metric N/A items, got ${gtCount}`);

  assert(consoleErrors.length === 0, `Console errors: ${consoleErrors.join(" | ")}`);
  assert(pageErrors.length === 0, `Page errors: ${pageErrors.join(" | ")}`);

  console.log("PLAYWRIGHT_E2E_PASS");
} finally {
  await browser.close();
}
