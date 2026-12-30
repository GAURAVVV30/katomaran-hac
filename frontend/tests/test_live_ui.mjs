/**
 * End-to-end Playwright verification for Live RTSP Streaming in YOLO-Katomaron Frontend.
 * Requires frontend/server.py running at http://127.0.0.1:8000 (or BASE_URL env var).
 */
import { createRequire } from "node:module";
import fs from "node:fs";
import path from "node:path";

const require = createRequire(import.meta.url);
const pw = require("D:/npm/Packages/node_modules/playwright");

const BASE_URL = process.env.BASE_URL || "http://127.0.0.1:8000";
const ARTIFACT_DIR = "C:/Users/moham/.gemini/antigravity/brain/f19668d3-b436-4865-8755-3527115aee2f";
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

  // 1. Verify exact palette tokens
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

  // 2. Start local RTSP test feed (broker + FFmpeg publisher)
  await page.click("#startTestFeedBtn");
  await page.waitForFunction(
    () => document.getElementById("brokerStatusBadge")?.textContent?.includes("Live:"),
    null,
    { timeout: 20000 }
  );
  const badgeText = (await page.textContent("#brokerStatusBadge")).trim();
  console.log("Broker badge:", badgeText);

  // 3. Probe RTSP stream
  await page.click("#probeStreamBtn");
  await page.waitForFunction(
    () => document.getElementById("liveNote")?.textContent?.includes("Reachable:"),
    null,
    { timeout: 15000 }
  );
  const noteText = (await page.textContent("#liveNote")).trim();
  console.log("Probe result:", noteText);

  // 4. Start live monitoring via visitor-counter/run.py
  const runLabel = (await page.textContent("#runBtn")).trim();
  assert(runLabel === "Start Live Monitoring", `Expected 'Start Live Monitoring', got '${runLabel}'`);
  await page.click("#runBtn");
  await page.waitForSelector("#progressCard:not(.hidden)", { timeout: 10000 });

  // Wait for live connection + at least 1 event or 14s
  await page.waitForFunction(
    () => {
      const pct = document.getElementById("progressPct")?.textContent?.trim();
      const ev = Number(document.getElementById("kpiEvents")?.textContent?.trim() || "0");
      return pct === "LIVE" && ev >= 1;
    },
    null,
    { timeout: 30000 }
  );

  // Let a few more seconds of live streaming accumulate
  await page.waitForTimeout(4000);
  await page.screenshot({ path: path.join(ARTIFACT_DIR, "live_running.png"), fullPage: true });

  // 5. Gracefully stop live monitoring
  await page.click("#stopBtn");
  await page.waitForFunction(
    () => {
      const p = document.getElementById("statusPill")?.textContent?.trim();
      return p === "Stopped" || p === "Completed";
    },
    null,
    { timeout: 20000 }
  );

  // Allow SSE final snapshot to arrive
  await page.waitForTimeout(800);

  const stoppedBadge = (await page.textContent("#progressPct")).trim();
  assert(
    stoppedBadge === "STOPPED" || stoppedBadge === "ENDED",
    `Expected progress badge STOPPED/ENDED after live stop, got '${stoppedBadge}'`
  );

  const visitors = (await page.textContent("#kpiVisitors")).trim();
  const events = (await page.textContent("#kpiEvents")).trim();
  const eventsSub = (await page.textContent("#kpiEventsSub")).trim();
  const fps = (await page.textContent("#kpiFps")).trim();
  console.log("Final live KPIs:", { visitors, events, eventsSub, fps });

  assert(Number(visitors) > 0, `Expected visitors > 0, got ${visitors}`);
  assert(Number(events) > 0, `Expected events > 0, got ${events}`);

  // 6. Verify all rendered face crop images loaded cleanly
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
  console.log("Live crop images:", imgCheck);
  assert(imgCheck.total > 0, "Expected at least one face crop image");
  assert(imgCheck.broken === 0, `Found ${imgCheck.broken} broken crop images`);

  // 7. Expand raw JSON & logs panel and verify metrics.json was written on graceful stop
  await page.click("#toggleRawBtn");
  await page.waitForSelector("#rawPanel:not(.hidden)");
  const rawMetrics = await page.textContent("#rawMetrics");
  assert(rawMetrics.includes('"fps"'), "Expected metrics.json content after graceful stop");

  await page.screenshot({ path: path.join(ARTIFACT_DIR, "live_stopped.png"), fullPage: true });

  // 8. Stop local test feed
  await page.click("#stopTestFeedBtn");
  await page.waitForSelector("#startTestFeedBtn:not(.hidden)", { timeout: 10000 });

  assert(consoleErrors.length === 0, `Console errors: ${consoleErrors.join(" | ")}`);
  assert(pageErrors.length === 0, `Page errors: ${pageErrors.join(" | ")}`);

  console.log("PLAYWRIGHT_LIVE_E2E_PASS");
} finally {
  await browser.close();
}
