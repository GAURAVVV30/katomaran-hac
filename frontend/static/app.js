const $ = (id) => document.getElementById(id);

const CONFIG_LABELS = {
  detection_frame_skip: "Frame skip",
  det_input_size: "YOLO input px",
  det_conf: "Det confidence",
  min_face_px: "Min face px",
  registration_min_quality: "Min reg quality",
  match_threshold: "Match threshold",
  track_max_age_s: "Track max age (s)",
  exit_grace_s: "Exit grace (s)",
  num_threads: "ORT threads (0=auto)",
  person_tracking_enabled: "Person-driven tracking (YOLOv8n)",
  bytetrack_torso_enabled: "ByteTrack + Torso fallback",
  motion_skip: "Motion-gated skip",
  mirror_fallback: "Mirror fallback",
  save_full_frames: "Save full-frame JPEGs",
  bytetrack_high_thresh: "BT high thresh",
  bytetrack_low_thresh: "BT low thresh",
  bytetrack_iou_thresh: "BT high IoU",
  bytetrack_low_iou_thresh: "BT low IoU",
  bytetrack_edge_max_age_s: "BT edge max age (s)",
  torso_match_threshold: "Torso match thresh",
  torso_max_gap_s: "Torso max gap (s)",
  torso_max_dist_frac: "Torso max dist frac",
  motion_heartbeat_s: "Motion heartbeat (s)",
  person_det_conf: "Person det conf",
  person_det_low_thresh: "Person low thresh",
  person_det_input_size: "Person input px",
  person_min_hits: "Person min hits",
  person_min_height_px: "Person min height px",
  person_torso_match_threshold: "Person torso thresh",
  person_torso_max_gap_s: "Person torso gap (s)",
  person_torso_max_dist_frac: "Person torso dist frac",
};

const state = {
  selectedSource: null, // { kind: "sample"|"upload"|"live", source_name, upload_id?, rtsp_url?, meta }
  defaults: {},
  currentJob: null,
  eventFilter: "all",
  eventSource: null,
  pollTimer: null,
};

function escHtml(val) {
  return String(val ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function isJobRunning() {
  return state.currentJob && (state.currentJob.status === "running" || state.currentJob.status === "queued");
}

function fmtBytes(bytes) {
  if (!bytes && bytes !== 0) return "—";
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function fmtNum(v, digits = 2, suffix = "") {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  return `${Number(v).toFixed(digits)}${suffix}`;
}

function showError(msg) {
  const el = $("errorBanner");
  if (!msg) {
    el.classList.add("hidden");
    el.textContent = "";
    return;
  }
  el.textContent = msg;
  el.classList.remove("hidden");
}

function setStatusPill(status) {
  const el = $("statusPill");
  el.className = "pill";
  const labelMap = {
    idle: "Idle",
    queued: "Queued",
    running: "Running",
    completed: "Completed",
    failed: "Failed",
    stopped: "Stopped",
  };
  el.textContent = labelMap[status] || status;
  if (status === "running" || status === "queued") el.classList.add("pill-running");
  else if (status === "completed") el.classList.add("pill-completed");
  else if (status === "failed" || status === "stopped") el.classList.add("pill-failed");
  else el.classList.add("pill-idle");
}

function renderVideoMeta(meta) {
  const strip = $("videoMetaStrip");
  if (!meta) {
    strip.classList.add("hidden");
    return;
  }
  const bits = [];
  if (meta.width && meta.height) bits.push(`${meta.width}×${meta.height}`);
  if (meta.fps) bits.push(`${meta.fps} fps`);
  if (meta.duration_s) bits.push(`${meta.duration_s}s`);
  if (meta.total_frames) bits.push(`${meta.total_frames} frames`);
  if (meta.size_bytes) bits.push(fmtBytes(meta.size_bytes));
  strip.innerHTML = bits.map((b) => `<span>${escHtml(b)}</span>`).join("");
  strip.classList.remove("hidden");
}

async function loadConfig() {
  const res = await fetch("/api/config");
  const data = await res.json();
  state.defaults = data.defaults || {};
  const grid = $("configGrid");
  grid.innerHTML = "";
  Object.entries(state.defaults).forEach(([key, val]) => {
    const wrap = document.createElement("div");
    if (typeof val === "boolean") {
      wrap.className = "config-item config-item-toggle";
      wrap.innerHTML = `
        <label for="cfg_${escHtml(key)}">${escHtml(CONFIG_LABELS[key] || key)}</label>
        <input id="cfg_${escHtml(key)}" data-key="${escHtml(key)}" type="checkbox" ${val ? "checked" : ""} />
      `;
    } else {
      wrap.className = "config-item";
      const step = Number.isInteger(val) ? "1" : "0.05";
      wrap.innerHTML = `
        <label for="cfg_${escHtml(key)}">${escHtml(CONFIG_LABELS[key] || key)}</label>
        <input class="input" id="cfg_${escHtml(key)}" data-key="${escHtml(key)}" type="number" step="${step}" value="${escHtml(val)}" />
      `;
    }
    grid.appendChild(wrap);
  });
}

function readConfigOverrides() {
  const out = {};
  document.querySelectorAll("#configGrid input[data-key]").forEach((inp) => {
    if (inp.type === "checkbox") {
      out[inp.dataset.key] = Boolean(inp.checked);
    } else if (inp.value !== "") {
      out[inp.dataset.key] = Number(inp.value);
    }
  });
  return out;
}

async function loadSamples() {
  const res = await fetch("/api/samples");
  const data = await res.json();
  const sel = $("sampleSelect");
  sel.innerHTML = "";
  const list = data.samples || [];
  if (!list.length) {
    sel.innerHTML = `<option value="">No samples found</option>`;
    return;
  }
  // Put video_sample1.mp4 first if present for convenience
  list.sort((a, b) => {
    if (a.name === "video_sample1.mp4") return -1;
    if (b.name === "video_sample1.mp4") return 1;
    return a.name.localeCompare(b.name);
  });
  list.forEach((s) => {
    const opt = document.createElement("option");
    opt.value = s.name;
    opt.textContent = `${s.name} (${fmtBytes(s.size_bytes)})`;
    sel.appendChild(opt);
  });
}

async function selectSample(name) {
  if (!name) return;
  showError("");
  const res = await fetch(`/api/samples/${encodeURIComponent(name)}/meta`);
  const meta = res.ok ? await res.json() : null;
  state.selectedSource = { kind: "sample", source_name: name, meta };
  $("dropTitle").textContent = `Selected sample: ${name}`;
  $("dropSub").textContent = "Ready to run via visitor-counter/run.py";
  renderVideoMeta(meta);
  $("runBtn").disabled = isJobRunning();
  $("uploadState").textContent = "Sample ready";
}

async function uploadFile(file) {
  if (!file) return;
  showError("");
  $("uploadState").textContent = `Uploading ${file.name} (${fmtBytes(file.size)})…`;
  $("runBtn").disabled = true;

  try {
    const res = await fetch("/api/upload", {
      method: "POST",
      headers: {
        "X-Filename": encodeURIComponent(file.name),
        "Content-Type": file.type || "application/octet-stream",
      },
      body: file,
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Upload failed");

    state.selectedSource = {
      kind: "upload",
      upload_id: data.upload_id,
      source_name: data.source_name,
      meta: data.video_meta,
    };
    $("dropTitle").textContent = data.source_name;
    $("dropSub").textContent = "Uploaded to local server · ready to run";
    renderVideoMeta(data.video_meta);
    $("uploadState").textContent = "Upload complete";
    $("runBtn").textContent = "Run Analysis";
    $("runBtn").disabled = isJobRunning();
  } catch (err) {
    $("uploadState").textContent = "";
    $("runBtn").disabled = !state.selectedSource || isJobRunning();
    showError(err.message);
  }
}

function closeStream() {
  if (state.eventSource) {
    state.eventSource.close();
    state.eventSource = null;
  }
  if (state.pollTimer) {
    clearInterval(state.pollTimer);
    state.pollTimer = null;
  }
}

function startFallbackPoll(jobId) {
  if (state.pollTimer) return;
  state.pollTimer = setInterval(async () => {
    try {
      const r = await fetch(`/api/jobs/${jobId}`);
      if (!r.ok) return;
      const snap = await r.json();
      renderJob(snap);
      if (snap.status !== "running" && snap.status !== "queued") {
        closeStream();
        loadJobs();
      }
    } catch {
      // Keep retrying transiently
    }
  }, 600);
}

function openStream(jobId) {
  closeStream();
  const es = new EventSource(`/api/jobs/${jobId}/stream`);
  state.eventSource = es;

  es.addEventListener("update", (e) => {
    const snap = JSON.parse(e.data);
    renderJob(snap);
  });

  es.addEventListener("done", (e) => {
    const snap = JSON.parse(e.data);
    renderJob(snap);
    closeStream();
    loadJobs();
  });

  es.onerror = () => {
    if (state.eventSource) {
      state.eventSource.close();
      state.eventSource = null;
    }
    if (isJobRunning()) {
      startFallbackPoll(jobId);
    }
  };
}

function renderLiveStatus(s) {
  const dot = $("brokerDot");
  const badge = $("brokerStatusBadge");
  const startBtn = $("startTestFeedBtn");
  const stopBtn = $("stopTestFeedBtn");
  const note = $("liveNote");
  if (!dot || !badge) return;

  dot.className = "live-dot";
  const hasReadyPath = (s.paths || []).some((p) => p.ready);
  if (hasReadyPath) {
    dot.classList.add("streaming");
    const names = s.paths.filter((p) => p.ready).map((p) => p.name).join(", ");
    badge.textContent = `Live: ${names}`;
  } else if (s.broker_running) {
    dot.classList.add("ready");
    badge.textContent = s.broker_backend === "python-rtsp-fallback" ? "Broker ready (RTSP/TCP)" : "MediaMTX ready";
  } else {
    badge.textContent = "Broker offline";
  }

  if (s.publisher) {
    startBtn.classList.add("hidden");
    stopBtn.classList.remove("hidden");
    $("rtspUrlInput").value = s.publisher.rtsp_url;
    note.textContent = `Streaming ${s.publisher.source_name} → ${s.publisher.rtsp_url}${s.publisher.loop ? " (looping)" : ""}.${s.broker_note ? " " + s.broker_note : ""}`;
  } else {
    startBtn.classList.remove("hidden");
    stopBtn.classList.add("hidden");
    note.textContent = s.broker_note || "";
  }
}

async function loadLiveStatus() {
  try {
    const res = await fetch("/api/live/status");
    if (!res.ok) return;
    renderLiveStatus(await res.json());
  } catch {
    // Ignore transient status fetch failure
  }
}

async function startTestFeed() {
  showError("");
  const sel = state.selectedSource;
  const useUpload = sel && sel.kind === "upload" && Boolean(sel.upload_id);
  const label = useUpload ? (sel.source_name || "uploaded video") : ($("sampleSelect").value || "video_sample1.mp4");
  const payload = useUpload
    ? { upload_id: sel.upload_id, stream_name: "live", loop: true }
    : { source_name: label, stream_name: "live", loop: true };
  const btn = $("startTestFeedBtn");
  btn.disabled = true;
  $("liveNote").textContent = `Starting local RTSP test feed from ${label}…`;
  try {
    const res = await fetch("/api/live/publisher/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Failed to start test feed");
    renderLiveStatus(data);
    selectLiveSource($("rtspUrlInput").value);
  } catch (err) {
    showError(err.message);
    $("liveNote").textContent = "";
  } finally {
    btn.disabled = false;
  }
}

async function stopTestFeed() {
  const btn = $("stopTestFeedBtn");
  btn.disabled = true;
  try {
    const res = await fetch("/api/live/publisher/stop", { method: "POST" });
    if (res.ok) renderLiveStatus(await res.json());
  } finally {
    btn.disabled = false;
  }
}

async function probeLiveStream() {
  showError("");
  const url = ($("rtspUrlInput").value || "").trim();
  if (!url) return;
  const btn = $("probeStreamBtn");
  btn.disabled = true;
  $("liveNote").textContent = `Checking ${url}…`;
  try {
    const res = await fetch("/api/live/probe", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Probe failed");
    if (data.reachable) {
      $("liveNote").textContent = `Reachable: ${data.width}×${data.height}${data.fps ? ` @ ${data.fps} fps` : ""} (${url})`;
      selectLiveSource(url, data);
    } else {
      $("liveNote").textContent = `Unreachable: ${data.error || "no frame received"}`;
    }
  } catch (err) {
    $("liveNote").textContent = "";
    showError(err.message);
  } finally {
    btn.disabled = false;
  }
}

function selectLiveSource(url, meta = null) {
  const cleaned = (url || $("rtspUrlInput").value || "").trim();
  if (!cleaned) return;
  showError("");
  const pathPart = cleaned.replace(/^rtsps?:\/\/[^/]+/i, "").replace(/^\/+/, "") || "live";
  state.selectedSource = {
    kind: "live",
    rtsp_url: cleaned,
    source_name: `rtsp:${pathPart}`,
    meta,
  };
  $("dropTitle").textContent = `Live RTSP: ${cleaned}`;
  $("dropSub").textContent = "Real-time monitoring via visitor-counter/run.py (LiveSource)";
  renderVideoMeta(meta);
  $("runBtn").textContent = "Start Live Monitoring";
  $("runBtn").disabled = isJobRunning();
  $("uploadState").textContent = "Live source selected";
}

async function startRun() {
  if (!state.selectedSource) return;
  showError("");
  $("runBtn").disabled = true;
  $("stopBtn").classList.remove("hidden");

  try {
    const payload = {
      source_kind: state.selectedSource.kind,
      source_name: state.selectedSource.source_name,
      config: readConfigOverrides(),
    };
    if (state.selectedSource.upload_id) {
      payload.upload_id = state.selectedSource.upload_id;
    }
    if (state.selectedSource.rtsp_url) {
      payload.rtsp_url = state.selectedSource.rtsp_url;
    }
    if (state.selectedSource.meta && state.selectedSource.kind === "live") {
      payload.video_meta = state.selectedSource.meta;
    }
    const res = await fetch("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const snap = await res.json();
    if (!res.ok) throw new Error(snap.error || "Failed to start job");
    renderJob(snap);
    openStream(snap.id);
    loadJobs();
  } catch (err) {
    $("runBtn").disabled = false;
    $("stopBtn").classList.add("hidden");
    showError(err.message);
  }
}

async function stopRun() {
  if (!state.currentJob) return;
  $("stopBtn").disabled = true;
  try {
    const res = await fetch(`/api/jobs/${state.currentJob.id}/stop`, { method: "POST" });
    if (res.ok) {
      const snap = await res.json();
      renderJob(snap);
    }
  } finally {
    $("stopBtn").disabled = false;
  }
}

function renderFpsChart(fpsByTenth) {
  const wrap = $("fpsChartWrap");
  if (!fpsByTenth || !fpsByTenth.length) {
    wrap.innerHTML = `<div class="empty-chart">Waiting for completed decile throughput (<code>fps_by_tenth</code>).</div>`;
    return;
  }
  const w = 460;
  const h = 136;
  const padL = 34;
  const padR = 14;
  const padT = 16;
  const padB = 24;
  const maxV = Math.max(...fpsByTenth, 1) * 1.15;
  const stepX = (w - padL - padR) / Math.max(1, fpsByTenth.length - 1);

  const pts = fpsByTenth.map((v, i) => {
    const x = padL + i * stepX;
    const y = padT + (1 - v / maxV) * (h - padT - padB);
    return { x, y, v, i };
  });

  const line = pts.map((p, i) => `${i === 0 ? "M" : "L"}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
  const area = `${line} L${pts[pts.length - 1].x.toFixed(1)},${(h - padB).toFixed(1)} L${pts[0].x.toFixed(1)},${(h - padB).toFixed(1)} Z`;

  const cs = getComputedStyle(document.documentElement);
  const cAccent = cs.getPropertyValue("--accent").trim() || "#C9F31D";
  const cObsidian = cs.getPropertyValue("--bg").trim() || "#0B0B0B";
  const cBorder = cs.getPropertyValue("--border").trim() || "#2C3F0E";
  const cMuted = cs.getPropertyValue("--ink-3").trim() || "#8D9B6E";
  const cArea = cs.getPropertyValue("--surface-elevated").trim() || "#1C2A06";

  const circles = pts
    .map(
      (p) =>
        `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="3.6" fill="${cObsidian}" stroke="${cAccent}" stroke-width="2"><title>Decile ${p.i + 1}: ${p.v} fps</title></circle>`
    )
    .join("");
  const xLabels = pts
    .map(
      (p) =>
        `<text x="${p.x.toFixed(1)}" y="${h - 6}" text-anchor="middle" font-size="10" fill="${cMuted}">${(p.i + 1) * 10}%</text>`
    )
    .join("");

  wrap.innerHTML = `
    <svg viewBox="0 0 ${w} ${h}" width="100%" height="136" role="img" aria-label="Throughput across run deciles">
      <line x1="${padL}" y1="${padT}" x2="${w - padR}" y2="${padT}" stroke="${cBorder}" stroke-dasharray="3 3" />
      <text x="${padL - 6}" y="${padT + 4}" text-anchor="end" font-size="10" fill="${cMuted}">${maxV.toFixed(0)}</text>
      <text x="${padL - 6}" y="${h - padB}" text-anchor="end" font-size="10" fill="${cMuted}">0</text>
      <path d="${area}" fill="${cArea}" fill-opacity="0.7" />
      <path d="${line}" fill="none" stroke="${cAccent}" stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round" />
      ${circles}
      ${xLabels}
    </svg>
  `;
}

function renderHistogram(elId, bins, isAlt = false) {
  const el = $(elId);
  if (!bins || !bins.length) {
    el.innerHTML = "";
    return;
  }
  const maxC = Math.max(...bins.map((b) => b.count), 1);
  el.innerHTML = bins
    .map((b) => {
      const pct = b.count > 0 ? Math.max(8, (b.count / maxC) * 100) : 4;
      const cls = isAlt ? "hist-bar alt" : "hist-bar";
      return `<div class="hist-bar-wrap" title="${b.range}: ${b.count}"><div class="${cls}" style="height:${pct.toFixed(0)}%"></div></div>`;
    })
    .join("");
}

function renderEvents(jobId, events) {
  const grid = $("eventsGrid");
  const filtered = (events || []).filter((ev) => state.eventFilter === "all" || ev.event === state.eventFilter);
  if (!filtered.length) {
    grid.innerHTML = `<div class="empty-state">No ${state.eventFilter === "all" ? "" : state.eventFilter + " "}events recorded yet.</div>`;
    return;
  }
  grid.innerHTML = filtered
    .map((ev) => {
      const badgeCls = ev.event === "entry" ? "ev-entry" : "ev-exit";
      const cropUrl = `/api/jobs/${encodeURIComponent(jobId)}/crop?path=${encodeURIComponent(ev.crop || "")}`;
      const faceId = escHtml(ev.face_id);
      const evLabel = escHtml(ev.event);
      return `
        <article class="event-card">
          <img src="${cropUrl}" alt="Visitor #${faceId} ${evLabel} crop" loading="lazy" />
          <div class="event-meta">
            <div class="event-top">
              <strong>Visitor #${faceId}</strong>
              <span class="ev-badge ${badgeCls}">${evLabel}</span>
            </div>
            <div class="hint-text">t = ${Number(ev.video_time_s).toFixed(2)}s</div>
          </div>
        </article>
      `;
    })
    .join("");
}

function renderConsistency(c) {
  const items = [
    {
      label: "SQLite ↔ JSONL match",
      ok: c.db_jsonl_match === true,
      pending: c.db_jsonl_match === null,
      val: c.db_jsonl_match === null ? "—" : `${c.db_events_count} / ${c.jsonl_events_count}`,
    },
    {
      label: "Face crops verified",
      ok: c.all_crops_valid === true,
      pending: c.crops_total === 0,
      val: `${c.crops_valid} / ${c.crops_total}`,
    },
    {
      label: "Entry / Exit balance",
      ok: c.balanced_entry_exit === true,
      pending: c.entries + c.exits === 0,
      val: `${c.entries} in · ${c.exits} out${c.open_visits ? ` (${c.open_visits} open)` : ""}`,
    },
    {
      label: "metrics.json written",
      ok: c.metrics_written === true,
      pending: !c.metrics_written,
      val: c.metrics_written ? "Verified" : "Pending",
    },
    {
      label: "events.log synced",
      ok: c.events_log_synced === true,
      pending: c.events_log_synced === null || c.events_log_synced === undefined,
      val:
        c.events_log_synced === null || c.events_log_synced === undefined
          ? "—"
          : `${c.log_crop_markers} / ${c.db_events_count}`,
    },
    {
      label: "Orphan / tmp files",
      ok: (c.orphan_crops || 0) === 0 && (c.leftover_tmp_files || 0) === 0,
      pending: false,
      val: `${c.orphan_crops || 0} orphan · ${c.leftover_tmp_files || 0} tmp`,
    },
  ];
  $("consistencyGrid").innerHTML = items
    .map((it) => {
      const cls = it.pending ? "check-pending" : it.ok ? "check-ok" : "check-warn";
      return `<div class="check-card ${cls}">${it.label}: <strong>${it.val}</strong></div>`;
    })
    .join("");
}

function renderJob(snap) {
  state.currentJob = snap;
  const t = snap.telemetry || {};
  const m = t.metrics || null;
  const rt = snap.runtime || {};
  const running = snap.status === "running" || snap.status === "queued";
  const isLive = Boolean(snap.is_live || snap.source_kind === "live");
  const ls = t.live_status || null;

  setStatusPill(snap.status);
  $("progressCard").classList.remove("hidden");
  $("phaseLabel").textContent = snap.phase || snap.status;
  $("jobIdBadge").textContent = `${snap.source_name} · #${snap.id}`;
  if (isLive) {
    if (running) {
      $("progressPct").textContent = ls?.connected ? "LIVE" : "CONNECTING";
      $("progressFill").style.width = "100%";
      $("progressFill").classList.add("active");
      $("progressBarWrap").setAttribute("aria-valuenow", "100");
    } else {
      const endedLabel = snap.status === "failed" ? "FAILED" : snap.status === "stopped" ? "STOPPED" : "ENDED";
      const pctVal = snap.status === "failed" ? 0 : 100;
      $("progressPct").textContent = endedLabel;
      $("progressFill").style.width = `${pctVal}%`;
      $("progressFill").classList.remove("active");
      $("progressBarWrap").setAttribute("aria-valuenow", String(pctVal));
    }
  } else {
    const pct = Math.max(0, Math.min(100, t.progress_pct || 0));
    $("progressPct").textContent = `${pct.toFixed(1)}%`;
    $("progressFill").style.width = `${pct}%`;
    $("progressFill").classList.toggle("active", running);
    $("progressBarWrap").setAttribute("aria-valuenow", String(Math.round(pct)));
  }

  $("rtVideoT").textContent = `${(t.last_video_t || 0).toFixed(2)}s${snap.video_meta?.duration_s ? ` / ${snap.video_meta.duration_s}s` : ""}`;
  $("rtWall").textContent = `${(rt.wall_s || 0).toFixed(1)}s`;
  $("rtFps").textContent = rt.est_fps !== null && rt.est_fps !== undefined ? `${rt.est_fps}` : "—";
  const cpuSum = snap.cpu_summary || rt.cpu_summary || null;
  $("rtCpu").textContent =
    rt.cpu_pct !== null && rt.cpu_pct !== undefined
      ? `${rt.cpu_pct}%`
      : cpuSum
        ? `${cpuSum.avg_load_pct}% avg (${cpuSum.cpu_s} CPU-s)`
        : "—";
  $("rtRss").textContent =
    rt.rss_mb !== null && rt.rss_mb !== undefined
      ? `${rt.rss_mb} MB`
      : cpuSum && cpuSum.peak_rss_mb
        ? `${cpuSum.peak_rss_mb} MB peak`
        : "—";
  $("rtPid").textContent = rt.pid ?? "—";

  if (cpuSum && cpuSum.cpu_s !== undefined) {
    $("kpiTotalCpu").textContent = `${cpuSum.cpu_s}s`;
    $("kpiTotalCpuSub").textContent = `${cpuSum.avg_cores} cores · ${cpuSum.avg_load_pct}% of ${cpuSum.logical_cores} · peak ${cpuSum.peak_rss_mb} MB`;
  } else {
    $("kpiTotalCpu").textContent = "—";
    $("kpiTotalCpuSub").textContent = "avg cores · % · peak RSS";
  }

  if (running) {
    $("stopBtn").classList.remove("hidden");
    $("stopBtn").textContent = isLive ? "Stop Live" : "Stop Run";
    $("runBtn").disabled = true;
  } else {
    $("stopBtn").classList.add("hidden");
    $("stopBtn").textContent = "Stop Run";
    $("runBtn").disabled = !state.selectedSource;
  }

  showError(snap.error || "");

  // KPIs
  $("kpiVisitors").textContent = t.unique_visitors ?? "—";
  if (typeof t.face_identified === "number" && typeof t.person_only === "number" && (t.person_only > 0 || snap.config?.person_tracking_enabled)) {
    $("kpiVisitorsSub").textContent = `${t.face_identified} face · ${t.person_only} person-only`;
  } else {
    $("kpiVisitorsSub").textContent = "from SQLite faces table";
  }
  $("kpiEvents").textContent = t.total_events ?? "—";
  $("kpiEventsSub").textContent = `${t.entries || 0} entries · ${t.exits || 0} exits`;
  $("kpiFps").textContent = m?.fps ?? rt.est_fps ?? "—";
  $("kpiFpsSub").textContent = m ? `final from metrics.json (${m.frames_processed} frames)` : "live estimate";

  if (m) {
    $("kpiLatency").textContent = `${m.latency_ms_p50} / ${m.latency_ms_p95}`;
    $("kpiLatencySub").textContent = `max ${m.latency_ms_max} ms`;
    const maxLat = Math.max(m.latency_ms_max || 1, 1);
    $("latBarP50").style.width = `${(m.latency_ms_p50 / maxLat) * 100}%`;
    $("latBarP95").style.width = `${(m.latency_ms_p95 / maxLat) * 100}%`;
    $("latBarMax").style.width = `100%`;
    $("latValP50").textContent = `${m.latency_ms_p50} ms`;
    $("latValP95").textContent = `${m.latency_ms_p95} ms`;
    $("latValMax").textContent = `${m.latency_ms_max} ms`;
    $("statRead").textContent = m.frames_read;
    $("statProcessed").textContent = m.frames_processed;
    $("statWall").textContent = `${m.wall_s}s`;
    renderFpsChart(m.fps_by_tenth || []);
  } else {
    $("kpiLatency").textContent = "—";
    $("kpiLatencySub").textContent = "finalized in metrics.json";
    $("latBarP50").style.width = "0%";
    $("latBarP95").style.width = "0%";
    $("latBarMax").style.width = "0%";
    $("latValP50").textContent = "—";
    $("latValP95").textContent = "—";
    $("latValMax").textContent = "—";
    $("statRead").textContent = "—";
    $("statProcessed").textContent = "—";
    $("statWall").textContent = `${(rt.wall_s || 0).toFixed(1)}s`;
    renderFpsChart([]);
  }

  // Quality & Similarity
  const qs = t.quality?.summary || {};
  $("qualityStats").textContent =
    qs.count > 0 ? `mean ${fmtNum(qs.mean, 2)} · min ${fmtNum(qs.min, 2)} · max ${fmtNum(qs.max, 2)} (n=${qs.count})` : "no samples yet";
  renderHistogram("qualityHist", t.quality?.histogram || [], false);

  const ss = t.similarity?.summary || {};
  const above = t.similarity?.above_threshold_pct;
  $("simStats").textContent =
    ss.count > 0
      ? `mean ${fmtNum(ss.mean, 3)} · ≥${t.similarity.threshold}: ${above ?? 0}% (n=${ss.count})`
      : "no matches yet";
  renderHistogram("simHist", t.similarity?.histogram || [], true);

  const tr = t.tracking || {};
  $("trStarted").textContent = tr.tracks_started ?? 0;
  $("trLost").textContent = tr.tracks_lost ?? 0;
  $("trReg").textContent = tr.registrations ?? 0;
  $("trRec").textContent = tr.recognitions ?? 0;
  $("trTorsoRec").textContent = tr.torso_recognitions ?? 0;
  $("trTorsoUpg").textContent = tr.torso_upgrades ?? 0;
  $("trSwitch").textContent = tr.id_switches ?? 0;

  // Consistency & raw
  if (t.consistency) renderConsistency(t.consistency);
  $("rawMetrics").textContent = m ? JSON.stringify(m, null, 2) : "Awaiting run completion…";
  $("rawLogs").textContent = (t.log_tail || []).join("\n") || "No logs yet…";

  // Events
  renderEvents(snap.id, t.events || []);
}

async function loadJobs() {
  const res = await fetch("/api/jobs");
  const data = await res.json();
  const list = $("jobsList");
  const jobs = data.jobs || [];
  if (!jobs.length) {
    list.innerHTML = `<div class="empty-state">No saved runs yet.</div>`;
    return;
  }
  list.innerHTML = jobs
    .map((j) => {
      const pillCls =
        j.status === "running" || j.status === "queued"
          ? "pill-running"
          : j.status === "completed"
            ? "pill-completed"
            : j.status === "stopped"
              ? "pill-stopped"
              : "pill-failed";
      return `
      <div class="job-row" data-job-id="${escHtml(j.id)}">
        <div>
          <strong>${escHtml(j.source_name)}</strong>
          <span class="meta-pill">#${escHtml(j.id)}</span>
        </div>
        <div class="job-row-meta">
          <span>${escHtml(j.unique_visitors ?? 0)} visitors</span>
          <span>${escHtml(j.total_events ?? 0)} events</span>
          <span>${j.fps ? `${escHtml(j.fps)} fps` : `${escHtml(j.progress_pct)}%`}</span>
          <span class="pill ${pillCls}">${escHtml(j.status)}</span>
        </div>
      </div>
    `;
    })
    .join("");

  list.querySelectorAll(".job-row").forEach((row) => {
    row.addEventListener("click", async () => {
      const id = row.dataset.jobId;
      const r = await fetch(`/api/jobs/${id}`);
      if (!r.ok) return;
      const snap = await r.json();
      renderJob(snap);
      if (snap.status === "running" || snap.status === "queued") openStream(id);
      else closeStream();
    });
  });
}

function applyTheme(theme) {
  const mode = theme === "light" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", mode);
  try {
    localStorage.setItem("yk_theme", mode);
  } catch {
    // Ignore storage errors
  }
  const btn = $("themeToggleBtn");
  if (btn) btn.textContent = mode === "light" ? "Dark Mode" : "Light Mode";
  if (state.currentJob?.telemetry?.metrics?.fps_by_tenth) {
    renderFpsChart(state.currentJob.telemetry.metrics.fps_by_tenth);
  }
}

function wireEvents() {
  const dropZone = $("dropZone");
  const fileInput = $("fileInput");

  fileInput.addEventListener("change", () => {
    if (fileInput.files?.[0]) uploadFile(fileInput.files[0]);
  });

  ["dragenter", "dragover"].forEach((evt) => {
    dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropZone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((evt) => {
    dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropZone.classList.remove("dragover");
    });
  });
  dropZone.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) uploadFile(file);
  });

  $("useSampleBtn").addEventListener("click", () => {
    $("runBtn").textContent = "Run Analysis";
    selectSample($("sampleSelect").value);
  });
  $("startTestFeedBtn").addEventListener("click", startTestFeed);
  $("stopTestFeedBtn").addEventListener("click", stopTestFeed);
  $("probeStreamBtn").addEventListener("click", probeLiveStream);
  $("useLiveBtn").addEventListener("click", () => selectLiveSource($("rtspUrlInput").value));
  $("runBtn").addEventListener("click", startRun);
  $("stopBtn").addEventListener("click", stopRun);
  $("refreshJobsBtn").addEventListener("click", loadJobs);
  $("themeToggleBtn").addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme") === "light" ? "light" : "dark";
    applyTheme(cur === "light" ? "dark" : "light");
  });

  $("toggleConfigBtn").addEventListener("click", () => {
    const drawer = $("configDrawer");
    const hidden = drawer.classList.toggle("hidden");
    $("toggleConfigBtn").setAttribute("aria-expanded", String(!hidden));
  });
  $("resetConfigBtn").addEventListener("click", () => {
    document.querySelectorAll("#configGrid input[data-key]").forEach((inp) => {
      const k = inp.dataset.key;
      if (!(k in state.defaults)) return;
      if (inp.type === "checkbox") inp.checked = Boolean(state.defaults[k]);
      else inp.value = state.defaults[k];
    });
  });

  $("toggleRawBtn").addEventListener("click", () => {
    $("rawPanel").classList.toggle("hidden");
  });

  document.querySelectorAll(".filter-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".filter-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.eventFilter = btn.dataset.filter;
      if (state.currentJob) {
        renderEvents(state.currentJob.id, state.currentJob.telemetry?.events || []);
      }
    });
  });
}

(async function init() {
  let savedTheme = "dark";
  try {
    savedTheme = localStorage.getItem("yk_theme") || "dark";
  } catch {
    // Ignore storage errors
  }
  applyTheme(savedTheme);
  wireEvents();
  await Promise.all([loadConfig(), loadSamples(), loadJobs(), loadLiveStatus()]);
})();
