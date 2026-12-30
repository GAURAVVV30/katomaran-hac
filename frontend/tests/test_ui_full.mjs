/**
 * Comprehensive Playwright E2E test covering EVERY button, toggle, filter, chart,
 * post-run Total CPU Utilization summary, zero-gradient flat Lime theme, file analysis,
 * live RTSP streaming, and historical run reload.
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
  const page = await browser.newPage({ viewport: { width: 1366, height: 920 } });
  page.on("console", (m) => {
    if (m.type() === "error") consoleErrors.push(m.text());
  });
  page.on("pageerror", (e) => pageErrors.push(e.message));

  await page.goto(BASE_URL, { waitUntil: "networkidle" });

  // 1. Verify centralized Lime palette & ZERO gradients anywhere
  const theme = await page.evaluate(() => {
    const cs = getComputedStyle(document.documentElement);
    const allEls = Array.from(document.querySelectorAll("*"));
    const gradients = [];
    for (const el of allEls) {
      const bg = getComputedStyle(el).backgroundImage || "";
      if (bg.includes("gradient(")) gradients.push({ tag: el.tagName, cls: el.className, bg });
    }
    const svgGrads = document.querySelectorAll("linearGradient, radialGradient").length;
    return {
      obsidian: cs.getPropertyValue("--color-obsidian").trim().toLowerCase(),
      moss: cs.getPropertyValue("--color-moss").trim().toLowerCase(),
      lime: cs.getPropertyValue("--color-lime").trim().toLowerCase(),
      cream: cs.getPropertyValue("--color-cream").trim().toLowerCase(),
      gradientsCount: gradients.length,
      svgGrads,
      sampleGrads: gradients.slice(0, 3),
    };
  });
  assert(theme.obsidian === "#0b0b0b", `Expected #0b0b0b, got ${theme.obsidian}`);
  assert(theme.moss === "#1c2a06", `Expected #1c2a06, got ${theme.moss}`);
  assert(theme.lime === "#c9f31d", `Expected #c9f31d, got ${theme.lime}`);
  assert(theme.cream === "#f6ffd9", `Expected #f6ffd9, got ${theme.cream}`);
  assert(theme.gradientsCount === 0, `Found CSS gradients: ${JSON.stringify(theme.sampleGrads)}`);
  assert(theme.svgGrads === 0, `Found SVG gradients: ${theme.svgGrads}`);
  console.log("Theme & zero-gradient check PASS:", theme);

  // 2. Test Pipeline Settings button, ByteTrack toggle, numeric edit, and Reset Defaults
  await page.click("#toggleConfigBtn");
  await page.waitForSelector("#configDrawer:not(.hidden)");
  const btToggle = page.locator("#cfg_bytetrack_torso_enabled");
  assert((await btToggle.count()) === 1, "Missing #cfg_bytetrack_torso_enabled toggle");
  assert(!(await btToggle.isChecked()), "Expected bytetrack_torso_enabled default false");
  await btToggle.check();
  assert(await btToggle.isChecked(), "Toggle did not check");
  await page.click("#resetConfigBtn");
  assert(!(await btToggle.isChecked()), "Reset Defaults did not uncheck toggle");
  // Now enable it for the actual sample run!
  await btToggle.check();
  await page.click("#toggleConfigBtn");
  await page.waitForSelector("#configDrawer.hidden", { state: "attached" });
  console.log("Pipeline Settings toggle & Reset Defaults PASS");

  // 3. Screenshot initial state
  await page.screenshot({ path: path.join(ARTIFACT_DIR, "lime_initial.png"), fullPage: true });

  // 4. Select sample video & run analysis with ByteTrack + Torso enabled
  await page.selectOption("#sampleSelect", "video_sample1.mp4");
  await page.click("#useSampleBtn");
  await page.waitForSelector("#videoMetaStrip:not(.hidden)");
  await page.click("#runBtn");
  await page.waitForFunction(
    () => document.getElementById("statusPill")?.textContent?.trim() === "Completed",
    null,
    { timeout: 60000 }
  );
  await page.waitForTimeout(500);

  // Verify post-run Total CPU Utilization card & KPIs
  const sampleKpis = {
    visitors: (await page.textContent("#kpiVisitors")).trim(),
    events: (await page.textContent("#kpiEvents")).trim(),
    fps: (await page.textContent("#kpiFps")).trim(),
    totalCpu: (await page.textContent("#kpiTotalCpu")).trim(),
    totalCpuSub: (await page.textContent("#kpiTotalCpuSub")).trim(),
    torsoRec: (await page.textContent("#trTorsoRec")).trim(),
    torsoUpg: (await page.textContent("#trTorsoUpg")).trim(),
  };
  assert(sampleKpis.visitors === "6", `Expected 6 visitors, got ${sampleKpis.visitors}`);
  assert(sampleKpis.events === "12", `Expected 12 events, got ${sampleKpis.events}`);
  assert(sampleKpis.totalCpu.endsWith("s") && sampleKpis.totalCpu !== "—", `Missing Total CPU-s: ${sampleKpis.totalCpu}`);
  assert(sampleKpis.totalCpuSub.includes("cores") && sampleKpis.totalCpuSub.includes("peak"), `Bad CPU sub: ${sampleKpis.totalCpuSub}`);
  console.log("Sample run KPIs + Total CPU PASS:", sampleKpis);

  // 5. Verify DB Durability / Integrity checks & zero SVG gradients after chart renders
  const consistencyText = (await page.textContent("#consistencyGrid")).trim();
  assert(consistencyText.includes("events.log synced"), "Missing events.log synced check");
  assert(consistencyText.includes("0 orphan · 0 tmp"), `Unexpected orphan/tmp check: ${consistencyText}`);
  const postChartSvgGrads = await page.evaluate(() => document.querySelectorAll("linearGradient, radialGradient").length);
  assert(postChartSvgGrads === 0, "Chart injected SVG gradient");

  // 6. Test Toggle Raw JSON / Logs button
  await page.click("#toggleRawBtn");
  await page.waitForSelector("#rawPanel:not(.hidden)");
  assert((await page.textContent("#rawMetrics")).includes("fps_by_tenth"), "Missing raw metrics.json");
  await page.click("#toggleRawBtn");
  await page.waitForSelector("#rawPanel.hidden", { state: "attached" });

  // 7. Test Crop filter buttons (Entries / Exits / All)
  await page.click('.filter-btn[data-filter="entry"]');
  const entryCount = await page.locator("#eventsGrid .event-card").count();
  await page.click('.filter-btn[data-filter="exit"]');
  const exitCount = await page.locator("#eventsGrid .event-card").count();
  await page.click('.filter-btn[data-filter="all"]');
  const allCount = await page.locator("#eventsGrid .event-card").count();
  assert(entryCount === 6 && exitCount === 6 && allCount === 12, `Bad filter counts: ${entryCount}/${exitCount}/${allCount}`);
  console.log("Filter buttons & Raw JSON toggle PASS");

  await page.screenshot({ path: path.join(ARTIFACT_DIR, "lime_completed.png"), fullPage: true });

  // 8. Test Refresh Recent Runs + reload a historical run
  await page.click("#refreshJobsBtn");
  await page.waitForTimeout(400);
  const firstJobId = await page.locator("#jobsList .job-row").first().getAttribute("data-job-id");
  assert(Boolean(firstJobId), "Missing recent job row");
  await page.locator("#jobsList .job-row").first().click();
  await page.waitForTimeout(400);
  assert((await page.textContent("#kpiTotalCpu")).trim().endsWith("s"), "Reloaded run lost Total CPU summary");
  console.log("Recent runs Refresh + reload PASS");

  // 9. Test Live RTSP flow: Start Test Feed -> Check Stream -> Use Live RTSP -> Start Live Monitoring -> Stop -> Stop Test Feed
  await page.selectOption("#sampleSelect", "video_sample1.mp4");
  await page.click("#startTestFeedBtn");
  await page.waitForFunction(
    () => document.getElementById("brokerStatusBadge")?.textContent?.includes("Live:"),
    null,
    { timeout: 20000 }
  );
  await page.click("#probeStreamBtn");
  await page.waitForFunction(
    () => document.getElementById("liveNote")?.textContent?.includes("Reachable:"),
    null,
    { timeout: 15000 }
  );
  await page.click("#useLiveBtn");
  await page.click("#runBtn");
  await page.waitForFunction(
    () => {
      const pct = document.getElementById("progressPct")?.textContent?.trim();
      const ev = Number(document.getElementById("kpiEvents")?.textContent?.trim() || "0");
      return pct === "LIVE" && ev >= 1;
    },
    null,
    { timeout: 35000 }
  );
  await page.waitForTimeout(2500);
  await page.click("#stopBtn");
  await page.waitForFunction(
    () => ["Stopped", "Completed"].includes(document.getElementById("statusPill")?.textContent?.trim() || ""),
    null,
    { timeout: 20000 }
  );
  await page.waitForTimeout(600);
  const liveCpu = (await page.textContent("#kpiTotalCpu")).trim();
  assert(liveCpu.endsWith("s") && liveCpu !== "—", `Missing live post-stop Total CPU: ${liveCpu}`);
  await page.screenshot({ path: path.join(ARTIFACT_DIR, "lime_live_stopped.png"), fullPage: true });
  await page.click("#stopTestFeedBtn");
  await page.waitForSelector("#startTestFeedBtn:not(.hidden)", { timeout: 10000 });
  console.log("Live RTSP full flow + post-stop Total CPU PASS:", liveCpu);

  // 10. Assert zero console or page errors
  assert(consoleErrors.length === 0, `Console errors: ${JSON.stringify(consoleErrors)}`);
  assert(pageErrors.length === 0, `Page errors: ${JSON.stringify(pageErrors)}`);
  console.log("PLAYWRIGHT_LIME_FULL_PASS");
} finally {
  await browser.close();
}
