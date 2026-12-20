/* EmbodiedRL Research Dashboard — Pure Vanilla ES6 (Zero build deps) */

const state = {
  activeTab: "b1",
  paused: false,
  inFlight: false,
  etags: new Map(),
  // Gate B1 state
  b1Overview: null,
  b1DatasetHash: null,
  b1DatasetDetail: null,
  b1Split: "dev",
  b1PairPage: 0,
  b1PairsData: null,
  b1SelectedRoot: null,
  b1PairDetail: null,
  b1FrameIdx: 7,
  b1ViewMode: "frame", // "frame" | "ghost" | "diff"
  b1ClipMode: "full",
  b1PlayTimer: null,
  // RLVR state
  rlvrRuns: [],
  rlvrCurrentRun: null,
  rlvrCompareRun: "",
  rlvrEma: false,
  rlvrMediaSig: "",
  // Colab & Logs state
  colabStatus: null,
  selectedLogPath: "",
  logOffset: null,
  logLines: [],
};

const $ = (id) => document.getElementById(id);
const esc = (s) =>
  String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const fmtPct = (v, d = 1) => (Number.isFinite(v) ? `${(100 * v).toFixed(d)}%` : "—");
const fmtNum = (v, d = 3) => (Number.isFinite(v) ? v.toFixed(d) : "—");

async function fetchJsonCached(url) {
  const headers = {};
  const prevEtag = state.etags.get(url);
  if (prevEtag) headers["If-None-Match"] = prevEtag;
  const resp = await fetch(url, { headers });
  if (resp.status === 304) return { unchanged: true, data: null };
  if (!resp.ok) throw new Error(`${resp.status} ${resp.statusText}`);
  const etag = resp.headers.get("ETag");
  if (etag) state.etags.set(url, etag);
  return { unchanged: false, data: await resp.json() };
}

function emaSmooth(points, alpha = 0.28) {
  if (!points.length) return [];
  let acc = points[0].y;
  return points.map((p, i) => {
    acc = i === 0 ? p.y : alpha * p.y + (1 - alpha) * acc;
    return { x: p.x, y: acc };
  });
}

function minMaxFinite(values) {
  let lo = Infinity;
  let hi = -Infinity;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (!Number.isFinite(v)) continue;
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  if (!Number.isFinite(lo)) return [0, 1];
  if (lo === hi) {
    const d = Math.abs(lo) * 0.1 + 0.1;
    return [lo - d, hi + d];
  }
  const pad = (hi - lo) * 0.08;
  return [lo - pad, hi + pad];
}

/* ==================== INTERACTIVE DUAL-Y SVG CHART ==================== */
function renderInteractiveChart({
  title,
  seriesList,
  xLabel = "step",
  yFmtLeft = (v) => v.toFixed(2),
  yFmtRight = null,
  refLines = [],
}) {
  const cleanSeries = seriesList.map((s) => ({
    ...s,
    axis: s.axis || "left",
    points: (s.points || [])
      .filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y))
      .slice()
      .sort((a, b) => a.x - b.x),
  }));
  const allPts = cleanSeries.flatMap((s) => s.points);
  if (!allPts.length) {
    return `<div class="chart-card"><h3><span>${esc(title)}</span></h3><div class="empty-state">Waiting for metrics…</div></div>`;
  }

  const hasRight = Boolean(yFmtRight) && cleanSeries.some((s) => s.axis === "right" && s.points.length);
  const W = 540, H = 205, padL = 52, padR = hasRight ? 52 : 16, padT = 14, padB = 26;

  let [xMin, xMax] = minMaxFinite(allPts.map((p) => p.x));
  // Tighten X range without 8% padding
  xMin = Infinity; xMax = -Infinity;
  for (const p of allPts) { if (p.x < xMin) xMin = p.x; if (p.x > xMax) xMax = p.x; }
  if (xMin === xMax) { xMin -= 1; xMax += 1; }

  const leftYs = cleanSeries.filter((s) => s.axis !== "right").flatMap((s) => s.points.map((p) => p.y));
  for (const r of refLines) if (r.axis !== "right" && Number.isFinite(r.y)) leftYs.push(r.y);
  const [yMinL, yMaxL] = minMaxFinite(leftYs);

  const rightYs = hasRight ? cleanSeries.filter((s) => s.axis === "right").flatMap((s) => s.points.map((p) => p.y)) : [0, 1];
  const [yMinR, yMaxR] = hasRight ? minMaxFinite(rightYs) : [0, 1];

  const sx = (x) => padL + ((x - xMin) / (xMax - xMin)) * (W - padL - padR);
  const syL = (y) => padT + (1 - (y - yMinL) / (yMaxL - yMinL)) * (H - padT - padB);
  const syR = (y) => padT + (1 - (y - yMinR) / (yMaxR - yMinR)) * (H - padT - padB);

  let grid = "";
  for (let i = 0; i <= 4; i++) {
    const frac = i / 4;
    const yvL = yMinL + frac * (yMaxL - yMinL);
    const yp = syL(yvL);
    grid += `<line x1="${padL}" y1="${yp.toFixed(1)}" x2="${W - padR}" y2="${yp.toFixed(1)}" stroke="#1e2a3f" stroke-width="1"/>`;
    grid += `<text x="${padL - 6}" y="${(yp + 3.5).toFixed(1)}" text-anchor="end" fill="#64748b" font-size="10">${esc(yFmtLeft(yvL))}</text>`;
    if (hasRight) {
      const yvR = yMinR + frac * (yMaxR - yMinR);
      grid += `<text x="${W - padR + 6}" y="${(yp + 3.5).toFixed(1)}" text-anchor="start" fill="#94a3b8" font-size="10">${esc(yFmtRight(yvR))}</text>`;
    }
  }
  grid += `<text x="${padL}" y="${H - 6}" fill="#64748b" font-size="10">${esc(xLabel)} ${Math.round(xMin)}</text>`;
  grid += `<text x="${W - padR}" y="${H - 6}" text-anchor="end" fill="#64748b" font-size="10">${esc(xLabel)} ${Math.round(xMax)}</text>`;

  for (const r of refLines) {
    if (!Number.isFinite(r.y)) continue;
    const yp = (r.axis === "right" ? syR : syL)(r.y);
    grid += `<line x1="${padL}" y1="${yp.toFixed(1)}" x2="${W - padR}" y2="${yp.toFixed(1)}" stroke="${r.color || "#f87171"}" stroke-width="1.3" stroke-dasharray="5 4"/>`;
    if (r.label) {
      grid += `<text x="${W - padR - 4}" y="${(yp - 4).toFixed(1)}" text-anchor="end" fill="${r.color || "#f87171"}" font-size="10">${esc(r.label)}</text>`;
    }
  }

  let paths = "";
  let legend = "";
  const hoverData = [];
  for (const s of cleanSeries) {
    if (!s.points.length) continue;
    const sy = s.axis === "right" && hasRight ? syR : syL;
    const fmt = s.axis === "right" && hasRight ? yFmtRight : yFmtLeft;
    const d = s.points.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ");
    const dash = s.dashed ? ` stroke-dasharray="4 3" opacity="0.82"` : "";
    paths += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.dashed ? 1.6 : 2}"${dash}/>`;
    if (s.points.length <= 24) {
      for (const p of s.points) {
        paths += `<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="2.8" fill="${s.color}"/>`;
      }
    }
    const last = s.points[s.points.length - 1].y;
    const axTag = hasRight ? (s.axis === "right" ? " [R]" : " [L]") : "";
    legend += `<span><i class="dot" style="background:${s.color}"></i>${esc(s.label)}${axTag}: ${esc(fmt(last))}</span>`;
    hoverData.push({ label: s.label, color: s.color, axis: s.axis, points: s.points, isRight: s.axis === "right" && hasRight });
  }

  const payloadAttr = esc(JSON.stringify({ xMin, xMax, padL, padR, W, xLabel, series: hoverData }));
  return `
    <div class="chart-card">
      <h3><span>${esc(title)}</span><span class="legend">${legend}</span></h3>
      <svg class="chart-svg" viewBox="0 0 ${W} ${H}" data-chart="${payloadAttr}">
        ${grid}
        ${paths}
        <line class="hover-line" x1="0" y1="${padT}" x2="0" y2="${H - padB}" stroke="#64748b" stroke-width="1" stroke-dasharray="3 3" visibility="hidden"/>
      </svg>
    </div>`;
}

function bindChartTooltips(container) {
  const tip = $("chartTooltip");
  container.querySelectorAll("svg.chart-svg[data-chart]").forEach((svg) => {
    let meta = null;
    try { meta = JSON.parse(svg.getAttribute("data-chart")); } catch { return; }
    const vline = svg.querySelector(".hover-line");
    svg.addEventListener("mousemove", (ev) => {
      const rect = svg.getBoundingClientRect();
      const relX = ((ev.clientX - rect.left) / rect.width) * meta.W;
      const clampedX = Math.max(meta.padL, Math.min(meta.W - meta.padR, relX));
      const xVal = meta.xMin + ((clampedX - meta.padL) / (meta.W - meta.padL - meta.padR)) * (meta.xMax - meta.xMin);
      if (vline) {
        vline.setAttribute("x1", clampedX.toFixed(1));
        vline.setAttribute("x2", clampedX.toFixed(1));
        vline.setAttribute("visibility", "visible");
      }
      const lines = [`<strong>${esc(meta.xLabel)} ≈ ${Math.round(xVal)}</strong>`];
      for (const s of meta.series) {
        let best = s.points[0], bestD = Infinity;
        for (const p of s.points) {
          const d = Math.abs(p.x - xVal);
          if (d < bestD) { bestD = d; best = p; }
        }
        if (best) {
          lines.push(`<span style="color:${s.color}">●</span> ${esc(s.label)}: ${Number(best.y).toPrecision(4)} (x=${best.x})`);
        }
      }
      tip.innerHTML = lines.join("<br/>");
      tip.hidden = false;
      tip.style.left = `${Math.min(window.innerWidth - 240, ev.clientX + 14)}px`;
      tip.style.top = `${Math.max(12, ev.clientY - 24)}px`;
    });
    svg.addEventListener("mouseleave", () => {
      if (vline) vline.setAttribute("visibility", "hidden");
      tip.hidden = true;
    });
  });
}

/* ==================== TAB 1: GATE B1 RENDERING ==================== */
async function refreshB1(force = false) {
  const res = force
    ? { unchanged: false, data: await (await fetch("/api/b1/overview")).json() }
    : await fetchJsonCached("/api/b1/overview");
  if (!res.unchanged && res.data) {
    state.b1Overview = res.data;
    renderB1Overview();
  }
  if (!state.b1DatasetHash && state.b1Overview?.primary_hash) {
    state.b1DatasetHash = state.b1Overview.primary_hash;
  }
  if (state.b1DatasetHash) {
    const detUrl = `/api/b1/dataset?hash=${encodeURIComponent(state.b1DatasetHash)}`;
    const dRes = force
      ? { unchanged: false, data: await (await fetch(detUrl)).json() }
      : await fetchJsonCached(detUrl);
    if (!dRes.unchanged && dRes.data && !dRes.data.error) {
      state.b1DatasetDetail = dRes.data;
      renderB1DatasetDetail();
      if (!state.b1PairsData && dRes.data.has_local_clips && dRes.data.splits?.length) {
        if (!dRes.data.splits.includes(state.b1Split)) state.b1Split = dRes.data.splits[0];
        await loadB1Pairs();
      }
    }
  }
}

function renderB1Overview() {
  const ov = state.b1Overview;
  if (!ov) return;
  const sel = $("b1DatasetSelect");
  const dsList = ov.datasets || [];
  const prevSig = Array.from(sel.options).map((o) => o.value).join(",");
  const newSig = dsList.map((d) => d.hash).join(",");
  if (prevSig !== newSig) {
    sel.innerHTML = dsList.length
      ? dsList
          .map((d) => {
            const win = d.window_ms ? `${d.window_ms}ms` : "rescued";
            const px = d.img_size ? ` · ${d.img_size}px` : "";
            const pr = d.probe_splits?.length ? " · PROBE" : "";
            return `<option value="${esc(d.hash)}">${esc(d.hash)} (${esc(win)}${esc(px)}${esc(pr)})</option>`;
          })
          .join("")
      : `<option value="">No B1 datasets found</option>`;
    if (!state.b1DatasetHash || !dsList.some((d) => d.hash === state.b1DatasetHash)) {
      state.b1DatasetHash = ov.primary_hash || (dsList[0]?.hash ?? null);
    }
    if (state.b1DatasetHash) sel.value = state.b1DatasetHash;
  }

  // Predictions overlay selector
  const predSel = $("b1PredRunSelect");
  const predRuns = (ov.training_runs || []).filter((r) => r.has_predictions);
  const pSig = predRuns.map((r) => r.id).join(",");
  if (predSel.dataset.sig !== pSig) {
    predSel.dataset.sig = pSig;
    predSel.innerHTML =
      `<option value="">None (Oracle only)</option>` +
      predRuns.map((r) => `<option value="${esc(r.id)}">${esc(r.name)} (${esc(r.variant)})</option>`).join("");
  }

  renderB1Gates(state.b1DatasetDetail?.gates || ov.gates || []);
  renderB1Smokes(ov.smokes || []);
  renderB1TrainingRuns(ov.training_runs || []);
}

function renderB1Gates(gates) {
  $("b1GatesGrid").innerHTML = gates
    .map(
      (g) => `
      <article class="gate-card status-${esc(g.status)}">
        <div class="gate-top">
          <span class="gate-title">${esc(g.title)}</span>
          <span class="pill pill-${esc(g.status)}">${esc(g.status)}</span>
        </div>
        <p class="gate-summary">${esc(g.summary)}</p>
        <ul class="gate-checks">${(g.checks || []).map((c) => `<li>${esc(c)}</li>`).join("")}</ul>
      </article>`
    )
    .join("");
}

function renderB1DatasetDetail() {
  const det = state.b1DatasetDetail;
  if (!det) return;
  renderB1Gates(det.gates || []);

  const vid = det.config_snapshot?.video || {};
  $("b1DatasetMeta").textContent = det.has_local_clips
    ? `${vid.history_frames || 8} frames · ${vid.history_hz || "?"} Hz · ${vid.img_size || "?"}px · splits: ${(det.splits || []).join(", ")}`
    : `Rescued Colab reports (no local RGB clips in data/b1/${det.hash})`;

  // Quick badges
  const badges = [];
  if (det.has_local_clips) badges.push(`<span class="pill pill-ok">Local RGB Clips</span>`);
  if (Object.keys(det.audits || {}).length) badges.push(`<span class="pill pill-info">Audit Ready</span>`);
  if (Object.keys(det.probes || {}).length) badges.push(`<span class="pill pill-GO">V-JEPA Probe Ready</span>`);
  $("b1QuickBadges").innerHTML = badges.join("");

  // Split dropdown for inspector
  const spSel = $("b1SplitSelect");
  const spList = det.splits || [];
  if (spSel.dataset.sig !== `${det.hash}:${spList.join(",")}`) {
    spSel.dataset.sig = `${det.hash}:${spList.join(",")}`;
    spSel.innerHTML = spList.length
      ? spList.map((s) => `<option value="${esc(s)}">${esc(s)}</option>`).join("")
      : `<option value="">No local splits</option>`;
    if (spList.length && !spList.includes(state.b1Split)) state.b1Split = spList[0];
    if (spList.length) spSel.value = state.b1Split;
  }

  // Probe section
  const probe = det.probes?.dev || Object.values(det.probes || {})[0] || null;
  renderB1Probe(probe);

  // Audit section
  const audit = det.audits?.dev || Object.values(det.audits || {})[0] || null;
  renderB1Audit(audit);
}

function renderB1Probe(probe) {
  if (!probe) {
    $("b1ProbeMeta").textContent = "Awaiting vjepa_probe_dev.json";
    $("b1ProbeBody").innerHTML = `<div class="empty-state">Waiting for Colab L4 <code>--probe-only</code> results. Once downloaded into <code>runs/b1/b1_smoke_reports/</code>, this matrix populates automatically.</div>`;
    return;
  }
  const sha = probe.checkpoint_sha256 || "";
  $("b1ProbeMeta").innerHTML =
    `split=<code>${esc(probe.split || "dev")}</code> · D_v=<code>${esc(probe.d_vis)}</code> · tokens=<code>${esc(probe.n_visual_tokens)}</code>` +
    (sha ? ` · ckpt SHA-256: <code title="${esc(sha)}">${esc(sha.slice(0, 16))}…</code>` : "");

  const modesObj = probe.modes || {};
  if (!Object.keys(modesObj).length) {
    if (probe.full_clip) modesObj.full = probe.full_clip;
    if (probe.repeat_last_frame) modesObj.repeat_last = probe.repeat_last_frame;
  }
  const modeOrder = ["full", "repeat_last", "repeat_first", "shuffle_frames", "reverse_frames"].filter((m) => modesObj[m]);

  const rowsHtml = modeOrder
    .map((m) => {
      const r = modesObj[m];
      const d4 = r.obs_direction?.balanced_accuracy;
      const d144 = r.obs_direction_full_tokens?.balanced_accuracy;
      const s4 = r.obs_speed?.balanced_accuracy;
      const s144 = r.obs_speed_full_tokens?.balanced_accuracy;
      const rot4 = r.obs_rotation?.balanced_accuracy;
      const rot144 = r.obs_rotation_full_tokens?.balanced_accuracy;
      const act4 = r.action_ridge_probe?.overall_success;
      const act144 = r.action_ridge_probe_full_tokens?.overall_success;
      const mlp = r.action_mlp_probe?.overall_success;
      const auprc = r.action_mlp_probe?.auprc;
      return `
        <tr>
          <td><strong>${esc(m)}</strong></td>
          <td class="num">${fmtPct(d4)}</td>
          <td class="num">${fmtPct(d144)}</td>
          <td class="num">${fmtPct(s4)}</td>
          <td class="num">${fmtPct(s144)}</td>
          <td class="num">${fmtPct(rot4)}</td>
          <td class="num">${fmtPct(rot144)}</td>
          <td class="num">${fmtPct(act4)}</td>
          <td class="num">${fmtPct(act144)}</td>
          <td class="num">${mlp != null ? `${fmtPct(mlp)} (${fmtNum(auprc, 3)})` : "—"}</td>
        </tr>`;
    })
    .join("");

  // Time-reversal flip panel & shortcut gains
  const rev = probe.time_reversal_flip_check;
  const gLast = probe.direction_gain_over_repeat_last_pp;
  const gFirst = probe.direction_gain_over_repeat_first_pp;
  const gFirstTok = probe.direction_gain_over_repeat_first_full_tokens_pp;

  const extraCards = `
    <div class="kpis" style="margin-top:12px;margin-bottom:0;">
      <div class="kpi">
        <div class="label">Gain vs repeat_last</div>
        <div class="val">${Number.isFinite(gLast) ? `${gLast >= 0 ? "+" : ""}${gLast.toFixed(1)} pp` : "—"}</div>
        <div class="sub">Target ≥ +10 pp</div>
      </div>
      <div class="kpi">
        <div class="label">Gain vs repeat_first (4D / 144-tok)</div>
        <div class="val">${Number.isFinite(gFirst) ? `${gFirst >= 0 ? "+" : ""}${gFirst.toFixed(1)}` : "—"} / ${Number.isFinite(gFirstTok) ? `${gFirstTok >= 0 ? "+" : ""}${gFirstTok.toFixed(1)} pp` : "—"}</div>
        <div class="sub">First-frame shortcut check</div>
      </div>
      <div class="kpi">
        <div class="label">Time-Reversal Flip (4D)</div>
        <div class="val">${rev?.summary_4d ? fmtPct(rev.summary_4d.reversed_matches_inverted_label_acc) : "—"}</div>
        <div class="sub">flip_rate=${rev?.summary_4d ? fmtPct(rev.summary_4d.flip_rate) : "—"} · GO ≥80%</div>
      </div>
      <div class="kpi">
        <div class="label">Time-Reversal Flip (144-tok)</div>
        <div class="val">${rev?.full_144_tokens ? fmtPct(rev.full_144_tokens.reversed_matches_inverted_label_acc) : "—"}</div>
        <div class="sub">flip_rate=${rev?.full_144_tokens ? fmtPct(rev.full_144_tokens.flip_rate) : "—"}</div>
      </div>
    </div>`;

  const shaBanner = sha
    ? `<div class="config-strip" style="margin-top:12px;margin-bottom:0;"><span class="chip">Pin in configs/gate_b1.yaml → checkpoint_sha256: "${esc(sha)}"</span></div>`
    : "";

  $("b1ProbeBody").innerHTML = `
    <div class="table-wrap">
      <table class="data-table">
        <thead>
          <tr>
            <th>Clip Mode</th>
            <th class="num">Dir (4D)</th>
            <th class="num">Dir (144)</th>
            <th class="num">Speed (4D)</th>
            <th class="num">Speed (144)</th>
            <th class="num">Rot (4D)</th>
            <th class="num">Rot (144)</th>
            <th class="num">Act Ridge 4D</th>
            <th class="num">Act Ridge 144</th>
            <th class="num">Act MLP (AUPRC)</th>
          </tr>
        </thead>
        <tbody>${rowsHtml}</tbody>
      </table>
    </div>
    ${extraCards}
    ${shaBanner}`;
}

function renderB1Audit(audit) {
  if (!audit || !audit.splits) {
    $("b1AuditHeadroomMeta").textContent = "";
    $("b1AuditBaselines").innerHTML = `<div class="empty-state">No <code>audit_dev.json</code> found for this dataset. Run <code>.venv/bin/python scripts/gate_b1.py audit --splits dev</code>.</div>`;
    $("b1ShortcutChart").innerHTML = `<div class="empty-state">No single-frame shortcut curve available.</div>`;
    $("b1IntegrityBody").innerHTML = `<div class="empty-state">No integrity checks available.</div>`;
    return;
  }
  const spName = audit.splits.dev ? "dev" : Object.keys(audit.splits)[0];
  const sr = audit.splits[spName];
  const hr = sr.headroom_over_strongest_cheap_pp ?? sr.headroom_over_rgb_tracker_pp;
  $("b1AuditHeadroomMeta").innerHTML = Number.isFinite(hr)
    ? `<span class="pill ${hr >= 10 ? "pill-GO" : "pill-DOUBT"}">Headroom ${hr >= 0 ? "+" : ""}${hr.toFixed(1)} pp</span>`
    : "";

  const bars = [
    { label: "Oracle (49 actions)", val: sr.oracle_success, color: "#4ade80" },
    { label: "Enhanced RGB Ridge", val: sr.baseline_enhanced_rgb_ridge?.overall_success, color: "#fbbf24" },
    { label: "RGB Ridge Tracker", val: sr.baseline_rgb_ridge_tracker?.overall_success, color: "#fb923c" },
    { label: "No-History Upper Bound", val: sr.no_history_bounds?.overall_no_history_upper_bound, color: "#38bdf8" },
    { label: "No-Image Fixed Action", val: sr.baseline_no_image_fixed?.overall_success, color: "#94a3b8" },
  ].filter((b) => Number.isFinite(b.val));

  $("b1AuditBaselines").innerHTML = `
    <div class="bar-list">
      ${bars
        .map(
          (b) => `
          <div class="bar-row">
            <span>${esc(b.label)}</span>
            <div class="bar-track"><div class="bar-fill" style="width:${(100 * b.val).toFixed(1)}%;background:${b.color}"></div></div>
            <span class="num">${fmtPct(b.val)}</span>
          </div>`
        )
        .join("")}
    </div>
    <div class="config-strip" style="margin-top:12px;margin-bottom:0;">
      <span class="chip">histories=${esc(sr.n_histories_total)}</span>
      <span class="chip">both_goals=${fmtPct(sr.both_goals_solvable_rate)}</span>
      <span class="chip">disjoint_upper=${fmtPct(sr.no_history_bounds?.disjoint_solvable_pairs_by_goal?.[0])}</span>
      <span class="chip">disjoint_lower=${fmtPct(sr.no_history_bounds?.disjoint_solvable_pairs_by_goal?.[1])}</span>
    </div>`;

  // Single-frame direction curve
  const sc = sr.direction_shortcuts;
  if (sc?.single_frame_direction_acc_by_ms && Object.keys(sc.single_frame_direction_acc_by_ms).length) {
    const pts = Object.entries(sc.single_frame_direction_acc_by_ms)
      .map(([ms, acc]) => ({ x: Number(ms), y: 100 * Number(acc) }))
      .filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y));
    $("b1ShortcutMeta").textContent = `Best 1-frame: ${fmtPct(sc.best_single_frame_direction_acc)} | Temp RGB: ${fmtPct(sc.temporal_rgb_direction_acc)}`;
    $("b1ShortcutChart").innerHTML = renderInteractiveChart({
      title: "Single-Frame Direction Accuracy vs Frame Timestamp (ms)",
      seriesList: [{ label: "1-frame dir%", color: "#38bdf8", points: pts }],
      xLabel: "t(ms)",
      yFmtLeft: (v) => `${v.toFixed(0)}%`,
      refLines: [{ y: 80, color: "#f87171", label: "80% shortcut cap" }],
    });
    bindChartTooltips($("b1ShortcutChart"));
  } else {
    $("b1ShortcutMeta").textContent = "Legacy Week 1 audit (no per-frame shortcut curve)";
    $("b1ShortcutChart").innerHTML = `<div class="empty-state">Re-run <code>gate_b1.py audit --splits dev</code> to generate per-frame direction shortcut metrics.</div>`;
  }

  // Integrity checklist
  const checks = [
    ["Zero Leakage", audit.zero_leakage_passed, audit.zero_leakage_passed ? "PASS" : "FAIL"],
    ["RGB Pairs Checked", sr.rgb_pairs_checked > 0 && (!sr.rgb_pairs_expected || sr.rgb_pairs_checked === sr.rgb_pairs_expected), `${sr.rgb_pairs_checked ?? 0}/${sr.rgb_pairs_expected ?? "?"}`],
    ["t=0 Pixel Mismatches", sr.rgb_t0_mismatches === 0, String(sr.rgb_t0_mismatches ?? "?")],
    ["Clip Hash Mismatches", (sr.clip_hash_mismatches ?? 0) === 0, String(sr.clip_hash_mismatches ?? 0)],
    ["Clip Times Mismatches", (sr.clip_times_mismatches ?? 0) === 0, String(sr.clip_times_mismatches ?? 0)],
    ["Reverse-Order Det.", sr.reverse_order_deterministic === true, String(sr.reverse_order_deterministic)],
    ["Task Ready", sr.task_ready === true, sr.task_ready ? "GO" : "NO-GO"],
  ];
  $("b1IntegrityMeta").textContent = `split=${spName}`;
  $("b1IntegrityBody").innerHTML = `<div class="check-grid">${checks
    .map(
      ([lbl, ok, txt]) =>
        `<div class="check-item"><span>${esc(lbl)}</span><span class="pill ${ok ? "pill-ok" : "pill-err"}">${esc(txt)}</span></div>`
    )
    .join("")}</div>`;
}

function renderB1Smokes(smokes) {
  if (!smokes.length) {
    $("b1SmokeBody").innerHTML = `<div class="empty-state">No <code>smoke_report.json</code> files yet. Run B1.1 / B1.2 smoke once Gate 1 (V-JEPA probe) passes.</div>`;
    return;
  }
  $("b1SmokeMeta").textContent = `${smokes.length} smoke report(s)`;
  $("b1SmokeBody").innerHTML = smokes
    .map(({ data: r }) => {
      const vram = Number(r.peak_vram_reserved_gb || 0);
      const pct = Math.min(100, (vram / 24.0) * 100);
      const ok = Boolean(r.technical_coupling_passed);
      return `
        <div class="check-item" style="flex-direction:column;align-items:stretch;margin-bottom:10px;">
          <div style="display:flex;justify-content:space-between;align-items:center;">
            <strong>${esc(r.variant)} (${esc(r.device)})</strong>
            <span class="pill ${ok ? "pill-GO" : "pill-KILL"}">${ok ? "COUPLING PASS" : "FAIL"}</span>
          </div>
          <div class="config-strip" style="margin:6px 0;">
            <span class="chip">95%@upd=${esc(r.reached_95pct_at_update ?? "no")}</span>
            <span class="chip">grad0=${fmtNum(r.first_projector_grad_norm, 4)}</span>
            <span class="chip">kvΔ=${fmtNum(r.kv_cache_vs_full_max_diff, 5)}</span>
            <span class="chip">reloadΔ=${fmtNum(r.reload_max_diff, 6)}</span>
            <span class="chip">49-act=${fmtNum(r.eval_49_actions_seconds, 2)}s</span>
            <span class="chip">text_only_logit=${fmtNum(r.text_only_direction_logit, 3)}</span>
          </div>
          <div class="bar-row" style="grid-template-columns:135px 1fr 74px;">
            <span class="muted-note">L4 VRAM (24 GB)</span>
            <div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%;background:${vram <= 22 ? "#4ade80" : "#f87171"}"></div></div>
            <span class="num">${vram.toFixed(2)} GB</span>
          </div>
        </div>`;
    })
    .join("");
}

function renderB1TrainingRuns(runs) {
  if (!runs.length) {
    $("b1TrainMeta").textContent = "Week 3–4 pending";
    $("b1TrainBody").innerHTML = `<div class="empty-state">No Week 3–4 B1 training runs in <code>runs/b1/</code> yet. Once B1.1 / B1.2 / B1.3 training runs write <code>metrics.jsonl</code> / <code>selection.json</code> / <code>scorecard.md</code>, variant comparison and OOD tables appear here automatically.</div>`;
    return;
  }
  $("b1TrainMeta").textContent = `${runs.length} run(s)`;
  const rows = runs
    .map((r) => {
      const m = r.last_metrics || {};
      return `
        <tr>
          <td><strong>${esc(r.name)}</strong></td>
          <td>${esc(r.variant)}</td>
          <td class="num">${esc(r.seed ?? "—")}</td>
          <td class="num">${esc(r.n_steps)}</td>
          <td class="num">${fmtPct(m.val_dir_bacc)}</td>
          <td class="num">${fmtPct(m.val_task_success)}</td>
          <td class="num">${fmtNum(m.val_auprc, 3)}</td>
          <td>${r.has_selection ? `<span class="pill pill-GO">LOCKED</span>` : `<span class="pill pill-info">DEV</span>`}</td>
        </tr>`;
    })
    .join("");
  $("b1TrainBody").innerHTML = `
    <div class="table-wrap">
      <table class="data-table">
        <thead><tr><th>Run</th><th>Variant</th><th class="num">Seed</th><th class="num">Steps</th><th class="num">Val Dir</th><th class="num">Val Succ</th><th class="num">AUPRC</th><th>State</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
    </div>`;
}

/* ==================== P2: INTERACTIVE B1 PAIR & 49-ACTION INSPECTOR ==================== */
async function loadB1Pairs() {
  if (!state.b1DatasetHash || !state.b1Split) return;
  const kind = $("b1KindSelect").value;
  const shape = $("b1ShapeSelect").value;
  const disjoint = $("b1DisjointOnly").checked ? "1" : "0";
  const q = $("b1PairSearch").value.trim();
  const predRun = $("b1PredRunSelect").value;
  const url =
    `/api/b1/pairs?hash=${encodeURIComponent(state.b1DatasetHash)}` +
    `&split=${encodeURIComponent(state.b1Split)}&page=${state.b1PairPage}&limit=40` +
    `&kind=${encodeURIComponent(kind)}&shape=${encodeURIComponent(shape)}` +
    `&disjoint=${disjoint}&q=${encodeURIComponent(q)}&run=${encodeURIComponent(predRun)}`;
  const resp = await fetch(url);
  if (!resp.ok) {
    $("b1PairList").innerHTML = `<div class="empty-state" style="padding:10px;">No local split clips for this dataset.</div>`;
    return;
  }
  const data = await resp.json();
  state.b1PairsData = data;

  // Populate shapes selector once
  const shSel = $("b1ShapeSelect");
  const shSig = (data.shapes || []).join(",");
  if (shSel.dataset.sig !== shSig) {
    shSel.dataset.sig = shSig;
    const prev = shSel.value;
    shSel.innerHTML =
      `<option value="all">All</option>` +
      (data.shapes || []).map((s) => `<option value="${esc(s)}">${esc(s)}</option>`).join("");
    if (prev && (data.shapes || []).includes(prev)) shSel.value = prev;
  }

  const start = data.page * data.limit + (data.total ? 1 : 0);
  const end = Math.min(data.total, (data.page + 1) * data.limit);
  $("b1PageInfo").textContent = `${start}–${end} of ${data.total}`;
  $("b1PagePrev").disabled = data.page <= 0;
  $("b1PageNext").disabled = end >= data.total;

  if (!data.items.length) {
    $("b1PairList").innerHTML = `<div class="empty-state" style="padding:10px;">No matching pairs.</div>`;
    return;
  }

  if (!state.b1SelectedRoot || !data.items.some((i) => i.root_id === state.b1SelectedRoot)) {
    state.b1SelectedRoot = data.items[0].root_id;
  }

  $("b1PairList").innerHTML = data.items
    .map((it) => {
      const selCls = it.root_id === state.b1SelectedRoot ? " selected" : "";
      const djBadge = it.all_disjoint ? `<span class="pill pill-ok">disjoint</span>` : `<span class="pill pill-warn">overlap</span>`;
      return `
        <button type="button" class="pair-item${selCls}" data-root="${esc(it.root_id)}">
          <div class="pair-item-top"><span>${esc(it.root_id)}</span>${djBadge}</div>
          <div class="pair-item-sub">
            <span>${esc(it.shape_name)} · |vy|=${it.vy_abs}</span>
            <span>ω=${it.omega}</span>
          </div>
        </button>`;
    })
    .join("");

  $("b1PairList").querySelectorAll(".pair-item").forEach((btn) => {
    btn.onclick = () => {
      state.b1SelectedRoot = btn.dataset.root;
      $("b1PairList").querySelectorAll(".pair-item").forEach((b) => b.classList.toggle("selected", b === btn));
      loadB1PairDetail();
    };
  });

  await loadB1PairDetail();
}

async function loadB1PairDetail() {
  if (!state.b1DatasetHash || !state.b1Split || !state.b1SelectedRoot) return;
  const predRun = $("b1PredRunSelect").value;
  const url =
    `/api/b1/pair?hash=${encodeURIComponent(state.b1DatasetHash)}` +
    `&split=${encodeURIComponent(state.b1Split)}` +
    `&root_id=${encodeURIComponent(state.b1SelectedRoot)}&run=${encodeURIComponent(predRun)}`;
  const resp = await fetch(url);
  if (!resp.ok) return;
  state.b1PairDetail = await resp.json();
  state.b1FrameIdx = Math.min(state.b1FrameIdx, Math.max(0, (state.b1PairDetail.n_frames || 8) - 1));
  renderB1PairDetail();
}

function buildClipImgUrl(historyId) {
  const frameSpec = state.b1ViewMode === "frame" ? String(state.b1FrameIdx) : state.b1ViewMode;
  return (
    `/api/b1/clip/${encodeURIComponent(state.b1DatasetHash)}/${encodeURIComponent(state.b1Split)}/` +
    `${encodeURIComponent(historyId)}/${encodeURIComponent(frameSpec)}.png?mode=${encodeURIComponent(state.b1ClipMode)}`
  );
}

function renderB1PairDetail() {
  const d = state.b1PairDetail;
  if (!d) return;
  const pos = d.variants?.pos;
  const neg = d.variants?.neg;
  const tms = d.times_ms || [-70, -60, -50, -40, -30, -20, -10, 0];
  const curMs = tms[state.b1FrameIdx] ?? 0;

  const t0Ok = d.t0_max_pixel_diff === 0;
  const t0Badge =
    d.t0_max_pixel_diff !== null
      ? `<span class="pill ${t0Ok ? "pill-GO" : "pill-KILL"}">t=0 max pixel Δ = ${d.t0_max_pixel_diff} (${t0Ok ? "BYTE-IDENTICAL" : "MISMATCH"})</span>`
      : "";
  const fullDiffBadge =
    d.full_clip_max_diff !== null ? `<span class="pill pill-info">full clip max Δ = ${d.full_clip_max_diff}</span>` : "";

  const paneHtml = (v, title) => {
    if (!v) return "";
    const hs = v.hidden_state || {};
    const obs = v.obs_labels || {};
    return `
      <div class="clip-pane">
        <div class="clip-pane-head">
          <span>${esc(title)} · <code>${esc(v.history_id)}</code></span>
          <span class="pill ${obs.moving_up ? "pill-ok" : "pill-warn"}">${obs.moving_up ? "↑ UP (+vy)" : "↓ DOWN (-vy)"}</span>
        </div>
        <img id="clipImg_${esc(v.variant)}" src="${buildClipImgUrl(v.history_id)}" alt="${esc(v.history_id)}" />
        <div class="state-chips">
          <span class="chip">y=${(1000 * Number(hs.y || 0)).toFixed(1)}mm</span>
          <span class="chip">vy=${Number(hs.vy || 0).toFixed(3)} m/s</span>
          <span class="chip">θ=${Number(hs.theta || 0).toFixed(2)} rad</span>
          <span class="chip">ω=${Number(hs.omega || 0).toFixed(2)} rad/s</span>
          <span class="chip">fast=${obs.fast_speed ? "Y" : "N"}</span>
          <span class="chip">cw=${obs.rotating_cw === null ? "—" : obs.rotating_cw ? "Y" : "N"}</span>
        </div>
      </div>`;
  };

  // Build 49-action push-offset heatmap rows
  const hmRows = [];
  for (const [vKey, vLabel] of [["pos", "pos (+vy)"], ["neg", "neg (-vy)"]]) {
    const v = d.variants?.[vKey];
    if (!v || !v.action_offsets_mm?.length) continue;
    for (const [gIdx, gLabel] of [[0, "Upper Zone"], [1, "Lower Zone"]]) {
      const succ = v.action_success?.[gIdx] || [];
      const crossed = v.action_crossed || [];
      const crossY = v.action_cross_y_m || [];
      const crossT = v.action_cross_time_ms || [];
      const pred = v.predictions?.[gIdx] || null;
      const scores = pred?.scores_49 || null;
      let argmaxIdx = -1;
      if (scores && scores.length) {
        let best = -Infinity;
        scores.forEach((sv, idx) => { if (Number.isFinite(sv) && sv > best) { best = sv; argmaxIdx = idx; } });
      }
      const winCount = succ.filter(Boolean).length;
      const cells = v.action_offsets_mm
        .map((off, idx) => {
          const cls = succ[idx] ? "win" : crossed[idx] ? "cross" : "miss";
          const am = idx === argmaxIdx ? " argmax" : "";
          const info = esc(
            JSON.stringify({
              row: `${vLabel} → ${gLabel}`,
              offset_mm: off,
              success: Boolean(succ[idx]),
              crossed: Boolean(crossed[idx]),
              cross_y_mm: crossY[idx] != null ? Number((1000 * crossY[idx]).toFixed(1)) : null,
              cross_time_ms: crossT[idx] != null ? Number(crossT[idx].toFixed(1)) : null,
              model_score: scores && scores[idx] != null ? Number(scores[idx].toFixed(3)) : null,
            })
          );
          return `<div class="hm-cell ${cls}${am}" data-hm="${info}"></div>`;
        })
        .join("");
      hmRows.push(`
        <div class="heatmap-row">
          <span class="heatmap-label">${esc(vLabel)} · ${esc(gLabel)}</span>
          <div class="heatmap-strip">${cells}</div>
          <span class="num muted-note">${winCount}/49 win</span>
        </div>`);
    }
  }

  $("b1PairDetail").innerHTML = `
    <div class="pair-controls">
      <strong>${esc(d.root_id)}</strong>
      ${t0Badge}
      ${fullDiffBadge}
      <div class="toolbar-group" style="margin-left:auto;">
        <button type="button" id="b1PlayBtn">${state.b1PlayTimer ? "Pause" : "▶ Play 8f"}</button>
        <label>Frame <input type="range" id="b1FrameSlider" min="0" max="${(d.n_frames || 8) - 1}" value="${state.b1FrameIdx}" />
          <code id="b1FrameTimeLabel">f${state.b1FrameIdx} (${curMs} ms)</code>
        </label>
        <button type="button" class="view-mode-btn ${state.b1ViewMode === "frame" ? "active-btn" : ""}" data-vm="frame">Frame</button>
        <button type="button" class="view-mode-btn ${state.b1ViewMode === "ghost" ? "active-btn" : ""}" data-vm="ghost">Motion Ghost</button>
        <button type="button" class="view-mode-btn ${state.b1ViewMode === "diff" ? "active-btn" : ""}" data-vm="diff">Diff ×5</button>
        <select id="b1ClipModeSelect" title="Temporal intervention preview">
          ${["full", "repeat_last", "repeat_first", "shuffle_frames", "reverse_frames"]
            .map((m) => `<option value="${m}" ${m === state.b1ClipMode ? "selected" : ""}>mode: ${m}</option>`)
            .join("")}
        </select>
      </div>
    </div>

    <div class="clip-compare">
      ${paneHtml(pos, "POS (+vy)")}
      ${paneHtml(neg, "NEG (-vy)")}
    </div>

    <div class="heatmap-wrap">
      <div class="card-head" style="margin-bottom:8px;">
        <h2>49-Action Push-Offset Map (−144 mm to +144 mm, step 6 mm)</h2>
        <div class="legend">
          <span><i class="dot" style="background:#16a34a"></i>Oracle Success</span>
          <span><i class="dot" style="background:#1e3a5f"></i>Crossed (Miss Zone)</span>
          <span><i class="dot" style="background:#161e2e"></i>No Cross</span>
          <span><i class="dot" style="background:#fbbf24"></i>Model Argmax</span>
        </div>
      </div>
      ${hmRows.join("")}
      <div class="heatmap-axis"><span>−144 mm</span><span>−72 mm</span><span>0 mm</span><span>+72 mm</span><span>+144 mm</span></div>
      <div class="heatmap-readout" id="hmReadout">Hover any of the 49 action offset bars to inspect cross_y, cross_time_ms, and model score.</div>
    </div>`;

  // Bind scrubber, view modes, intervention preview, and heatmap hover
  const updateImgs = () => {
    const tmsCur = tms[state.b1FrameIdx] ?? 0;
    const lbl = $("b1FrameTimeLabel");
    if (lbl) lbl.textContent = `f${state.b1FrameIdx} (${tmsCur} ms)`;
    if (pos && $("clipImg_pos")) $("clipImg_pos").src = buildClipImgUrl(pos.history_id);
    if (neg && $("clipImg_neg")) $("clipImg_neg").src = buildClipImgUrl(neg.history_id);
  };

  $("b1FrameSlider").oninput = (e) => {
    state.b1FrameIdx = Number(e.target.value);
    state.b1ViewMode = "frame";
    $("b1PairDetail").querySelectorAll(".view-mode-btn").forEach((b) => b.classList.toggle("active-btn", b.dataset.vm === "frame"));
    updateImgs();
  };

  $("b1PlayBtn").onclick = () => {
    if (state.b1PlayTimer) {
      clearInterval(state.b1PlayTimer);
      state.b1PlayTimer = null;
      $("b1PlayBtn").textContent = "▶ Play 8f";
    } else {
      state.b1ViewMode = "frame";
      $("b1PlayBtn").textContent = "Pause";
      state.b1PlayTimer = setInterval(() => {
        state.b1FrameIdx = (state.b1FrameIdx + 1) % (d.n_frames || 8);
        const sl = $("b1FrameSlider");
        if (sl) sl.value = String(state.b1FrameIdx);
        updateImgs();
      }, 280);
    }
  };

  $("b1PairDetail").querySelectorAll(".view-mode-btn").forEach((btn) => {
    btn.onclick = () => {
      if (state.b1PlayTimer) { clearInterval(state.b1PlayTimer); state.b1PlayTimer = null; $("b1PlayBtn").textContent = "▶ Play 8f"; }
      state.b1ViewMode = btn.dataset.vm;
      $("b1PairDetail").querySelectorAll(".view-mode-btn").forEach((b) => b.classList.toggle("active-btn", b === btn));
      updateImgs();
    };
  });

  $("b1ClipModeSelect").onchange = (e) => {
    state.b1ClipMode = e.target.value;
    updateImgs();
  };

  const readout = $("hmReadout");
  $("b1PairDetail").querySelectorAll(".hm-cell[data-hm]").forEach((cell) => {
    cell.addEventListener("mouseenter", () => {
      try {
        const info = JSON.parse(cell.getAttribute("data-hm"));
        readout.textContent =
          `${info.row} | offset=${info.offset_mm >= 0 ? "+" : ""}${info.offset_mm} mm | ` +
          `${info.success ? "ORACLE WIN" : info.crossed ? "CROSSED (MISS)" : "NO CROSS"} | ` +
          `cross_y=${info.cross_y_mm ?? "—"} mm | cross_t=${info.cross_time_ms ?? "—"} ms` +
          (info.model_score !== null ? ` | model_score=${info.model_score}` : "");
      } catch { /* ignore */ }
    });
  });
}

/* ==================== TAB 2: RLVR RUNS RENDERING ==================== */
async function refreshRlvr(force = false) {
  const runsRes = force
    ? { unchanged: false, data: await (await fetch("/api/runs")).json() }
    : await fetchJsonCached("/api/runs");
  if (!runsRes.unchanged && Array.isArray(runsRes.data)) {
    state.rlvrRuns = runsRes.data;
    const sel = $("runSelect");
    const cmp = $("compareSelect");
    const sig = state.rlvrRuns.join(",");
    if (sel.dataset.sig !== sig) {
      sel.dataset.sig = sig;
      sel.innerHTML = state.rlvrRuns.map((r) => `<option value="${esc(r)}">${esc(r)}</option>`).join("");
      cmp.innerHTML = `<option value="">None</option>` + state.rlvrRuns.map((r) => `<option value="${esc(r)}">${esc(r)}</option>`).join("");
      if (!state.rlvrCurrentRun || !state.rlvrRuns.includes(state.rlvrCurrentRun)) {
        state.rlvrCurrentRun = state.rlvrRuns[0] || null;
      }
      if (state.rlvrCurrentRun) sel.value = state.rlvrCurrentRun;
      if (state.rlvrCompareRun && state.rlvrRuns.includes(state.rlvrCompareRun)) cmp.value = state.rlvrCompareRun;
    }
  }
  if (!state.rlvrCurrentRun) {
    $("rlvrStatus").textContent = "No RLVR runs in runs/ yet.";
    return;
  }

  const runUrl = `/api/run?name=${encodeURIComponent(state.rlvrCurrentRun)}`;
  const res = force
    ? { unchanged: false, data: await (await fetch(runUrl)).json() }
    : await fetchJsonCached(runUrl);
  if (res.unchanged && !force) return;
  const data = res.data;

  let cmpData = null;
  if (state.rlvrCompareRun && state.rlvrCompareRun !== state.rlvrCurrentRun) {
    try {
      const cResp = await fetch(`/api/run?name=${encodeURIComponent(state.rlvrCompareRun)}`);
      if (cResp.ok) cmpData = await cResp.json();
    } catch { /* ignore */ }
  }

  renderRlvrData(data, cmpData);
}

function renderRlvrData(data, cmpData) {
  const rows = data.metrics || [];
  const last = rows[rows.length - 1] || {};
  const valRows = rows.filter((r) => Number.isFinite(r.val_mean_reward));
  const lastVal = valRows[valRows.length - 1] || {};

  $("rlvrStatus").textContent = `${rows.length} steps · backend=${data.backend || "?"}`;

  // Config strip
  const cfgStrip = $("rlvrConfigStrip");
  if (data.config && typeof data.config === "object") {
    const keys = ["model", "backend", "turns", "group_size", "max_tokens", "kl_beta", "grad_clip", "curriculum", "reward_mode"];
    const chips = keys
      .filter((k) => data.config[k] !== undefined && data.config[k] !== null)
      .map((k) => `<span class="chip">${esc(k)}=${esc(data.config[k])}</span>`);
    cfgStrip.innerHTML = chips.join("");
    cfgStrip.hidden = chips.length === 0;
  } else {
    cfgStrip.hidden = true;
  }

  const kpis = [
    ["Step", last.step ?? "—"],
    ["Train Reward", fmtNum(last.mean_reward, 3)],
    ["Val Reward", fmtNum(lastVal.val_mean_reward, 3)],
    ["Val Success", fmtPct(lastVal.val_success_rate, 0)],
    ["Valid Code %", fmtPct(last.valid_rate, 0)],
    ["Repair Rate", last.repair_rate != null ? fmtPct(last.repair_rate, 0) : "—"],
    ["Mean Tok / Trunc", Number.isFinite(last.mean_tokens) ? `${last.mean_tokens.toFixed(0)} (${fmtPct(last.truncated_rate || 0, 0)})` : "—"],
    ["Decode Speed", Number.isFinite(last.gen_tok_per_s) ? `${last.gen_tok_per_s.toFixed(1)} tok/s` : "—"],
    [data.memory_label || "Peak Memory", Number.isFinite(last.peak_metal_gb) ? `${last.peak_metal_gb.toFixed(2)} GB` : "—"],
  ];
  $("kpis").innerHTML = kpis
    .map(([l, v]) => `<div class="kpi"><div class="label">${esc(l)}</div><div class="val">${esc(v)}</div></div>`)
    .join("");

  const pts = (srcRows, key, scale = 1.0) => {
    const raw = (srcRows || [])
      .filter((r) => Number.isFinite(r.step) && Number.isFinite(r[key]))
      .map((r) => ({ x: r.step, y: r[key] * scale }));
    return state.rlvrEma && raw.length > 4 ? emaSmooth(raw) : raw;
  };

  const rewardSeries = [
    { label: "train", color: "#38bdf8", points: pts(rows, "mean_reward") },
    { label: "val", color: "#4ade80", points: pts(rows, "val_mean_reward") },
  ];
  const t1Pts = pts(rows, "t1_mean_reward");
  if (t1Pts.length) rewardSeries.push({ label: "turn-1", color: "#fbbf24", points: t1Pts, dashed: true });
  if (cmpData?.metrics?.length) {
    rewardSeries.push({ label: `cmp train`, color: "#c084fc", points: pts(cmpData.metrics, "mean_reward"), dashed: true });
    rewardSeries.push({ label: `cmp val`, color: "#f472b6", points: pts(cmpData.metrics, "val_mean_reward"), dashed: true });
  }

  const rateSeries = [
    { label: "train valid%", color: "#fbbf24", points: pts(rows, "valid_rate", 100) },
    { label: "val succ%", color: "#4ade80", points: pts(rows, "val_success_rate", 100) },
  ];
  const repPts = pts(rows, "repair_rate", 100);
  if (repPts.length) rateSeries.push({ label: "repair%", color: "#38bdf8", points: repPts, dashed: true });
  if (cmpData?.metrics?.length) {
    rateSeries.push({ label: "cmp val succ%", color: "#f472b6", points: pts(cmpData.metrics, "val_success_rate", 100), dashed: true });
  }

  $("charts").innerHTML = [
    renderInteractiveChart({ title: "Mean Reward (Train vs Val)", seriesList: rewardSeries, yFmtLeft: (v) => v.toFixed(3) }),
    renderInteractiveChart({ title: "Valid Rate, Val Success & Repair (%)", seriesList: rateSeries, yFmtLeft: (v) => `${v.toFixed(0)}%` }),
    renderInteractiveChart({
      title: "KL Anchor (Left) & Grad Norm (Right)",
      seriesList: [
        { label: "KL", color: "#c084fc", axis: "left", points: pts(rows, "kl") },
        { label: "grad_norm", color: "#f87171", axis: "right", points: pts(rows, "grad_norm") },
      ],
      yFmtLeft: (v) => v.toFixed(4),
      yFmtRight: (v) => v.toFixed(2),
    }),
    renderInteractiveChart({
      title: `Step Latency s (Left) & ${data.memory_label || "Peak Memory"} GB (Right)`,
      seriesList: [
        { label: "step_s", color: "#38bdf8", axis: "left", points: pts(rows, "step_seconds") },
        { label: "peak_GB", color: "#fb923c", axis: "right", points: pts(rows, "peak_metal_gb") },
      ],
      yFmtLeft: (v) => `${v.toFixed(0)}s`,
      yFmtRight: (v) => `${v.toFixed(1)}G`,
    }),
    renderInteractiveChart({
      title: "Completion Tokens (Left) & Truncated % (Right)",
      seriesList: [
        { label: "mean_tok", color: "#38bdf8", axis: "left", points: pts(rows, "mean_tokens") },
        { label: "trunc%", color: "#f87171", axis: "right", points: pts(rows, "truncated_rate", 100) },
      ],
      yFmtLeft: (v) => v.toFixed(0),
      yFmtRight: (v) => `${v.toFixed(0)}%`,
    }),
  ].join("");
  bindChartTooltips($("charts"));

  // Errors & alerts
  const errSummary = data.error_summary || { total_crashes: 0, top_errors: [], sandbox_warnings: [] };
  const alertEl = $("sandboxAlert");
  if (errSummary.sandbox_warnings?.length) {
    alertEl.style.display = "block";
    alertEl.innerHTML =
      `<strong>SANDBOX / INFRA ALERT (${errSummary.sandbox_warnings.length}):</strong> ` +
      errSummary.sandbox_warnings.slice(0, 2).map((w) => `<code>${esc(w)}</code>`).join(" · ");
  } else {
    alertEl.style.display = "none";
  }
  $("errMeta").textContent = errSummary.total_crashes ? `${errSummary.total_crashes} total crashes` : "0 crashes";
  if (errSummary.top_errors?.length) {
    const rowsHtml = errSummary.top_errors
      .map(
        (e) => `
        <tr>
          <td class="${e.is_infra ? "badge-err" : "badge-fail"}">${esc(e.label)}</td>
          <td class="num">${e.count}</td>
          <td style="color:var(--muted);font-family:var(--mono);white-space:normal;">${esc(e.sample || "—")}</td>
        </tr>`
      )
      .join("");
    $("errBody").innerHTML = `<div class="table-wrap"><table class="data-table"><thead><tr><th>Error Type</th><th class="num">Count</th><th>Sample</th></tr></thead><tbody>${rowsHtml}</tbody></table></div>`;
  } else {
    $("errBody").innerHTML = `<span class="badge-ok">Clean run — no crashes recorded.</span>`;
  }

  // GIF Media Grid — ONLY re-render when signature changes so GIF playback NEVER resets on poll!
  const media = data.eval_media || [];
  $("gifCount").textContent = `${media.length} clips`;
  const latest12 = media.slice().reverse().slice(0, 12);
  const mSig = `${state.rlvrCurrentRun}|` + latest12.map((m) => `${m.file}:${m.mtime}`).join(",");
  if (mSig !== state.rlvrMediaSig) {
    state.rlvrMediaSig = mSig;
    $("mediaGrid").innerHTML =
      latest12
        .map(
          (m) => `
          <div class="gif-card">
            <img loading="lazy" src="/media/${encodeURIComponent(state.rlvrCurrentRun)}/${encodeURIComponent(m.file)}?t=${m.mtime}" alt="${esc(m.task_id)}" />
            <div class="gif-meta">
              <span>step ${esc(m.step)} · ${esc(m.task_id)}</span>
              <span class="${m.success ? "badge-ok" : "badge-fail"}">r=${fmtNum(m.reward, 2)}</span>
            </div>
          </div>`
        )
        .join("") || `<div class="empty-state">No eval GIFs rendered yet.</div>`;
  }

  // Best controller code — ALWAYS clear stale code on run switch!
  if (data.best_controller) {
    $("codeMeta").textContent = `step ${data.best_controller.step} | reward=${fmtNum(data.best_controller.reward, 3)}`;
    $("bestCode").textContent = data.best_controller.code || "";
  } else {
    $("codeMeta").textContent = "none";
    $("bestCode").textContent = "No best controller recorded for this run.";
  }
}

/* ==================== TAB 3: COLAB & LIVE LOGS ==================== */
async function refreshColab(force = false) {
  const res = force
    ? { unchanged: false, data: await (await fetch("/api/colab/status")).json() }
    : await fetchJsonCached("/api/colab/status");
  if (!res.unchanged && res.data) {
    state.colabStatus = res.data;
    renderColabOverview();
  }
  if (state.selectedLogPath) {
    await pollLogTail();
  }
}

function renderColabOverview() {
  const cs = state.colabStatus;
  if (!cs) return;

  // Live indicator dot if any log modified within last 90 seconds
  const nowSec = Date.now() / 1000;
  const recentLog = (cs.logs || []).find((l) => nowSec - l.mtime < 90);
  $("colabLiveDot").hidden = !recentLog;

  // Stage progress card (prefer newest live B1 log or newest status.json)
  const b1Log = (cs.logs || []).find((l) => l.live_stages);
  const latestStatus = (cs.statuses || [])[0];
  const stageOrder = cs.stage_order || [];
  if (b1Log || latestStatus) {
    const ls = b1Log?.live_stages;
    const stData = latestStatus?.data;
    const doneSet = new Set([...(ls?.stages_completed || []), ...(stData?.stages_completed || [])]);
    const active = ls?.active_stage || null;
    const hasErr = Boolean((ls?.errors && ls.errors.length) || (stData && stData.ok === false));
    $("colabStageMeta").textContent = b1Log
      ? `Log: ${b1Log.path} (${(b1Log.size / 1024).toFixed(1)} KB)`
      : `Status: ${latestStatus.path}`;

    const chips = stageOrder
      .map((s) => {
        const cls = doneSet.has(s) ? "done" : s === active ? (hasErr ? "error" : "active") : "";
        return `<span class="stage-chip ${cls}">${esc(s)}</span>`;
      })
      .join("");
    const metaChips = [];
    if (ls?.gpu) metaChips.push(`<span class="chip">${esc(ls.gpu)}</span>`);
    if (ls?.checkpoint_sha256) metaChips.push(`<span class="chip">V-JEPA sha256=${esc(ls.checkpoint_sha256.slice(0, 16))}…</span>`);
    if (stData?.elapsed_seconds != null) {
      metaChips.push(`<span class="chip">elapsed=${stData.elapsed_seconds}s / ${stData.max_runtime_s || "?"}s</span>`);
    }
    const errHtml =
      (ls?.errors || []).length || stData?.error
        ? `<div class="alert-banner" style="display:block;margin-top:8px;margin-bottom:0;">${esc(stData?.error || ls.errors[ls.errors.length - 1])}</div>`
        : "";
    $("colabStageBody").innerHTML = `
      <div class="stage-track">${chips}</div>
      ${ls?.progress_note ? `<div class="muted-note" style="font-family:var(--mono);margin-bottom:8px;">${esc(ls.progress_note)}</div>` : ""}
      <div class="config-strip" style="margin-bottom:0;">${metaChips.join("")}</div>
      ${errHtml}`;
  }

  // CU Budget tracker (100 CU cap)
  const cu = cs.cu_budget;
  if (cu) {
    const cap = cu.plan.total_cap_cu || 100;
    const spent = cu.spent_total_cu || 0;
    $("cuBudgetMeta").textContent = `${spent.toFixed(2)} / ${cap.toFixed(0)} CU`;
    const phaseRows = (cu.plan.phases || [])
      .map((ph) => {
        const s = Number(cu.spent_by_phase?.[ph.id] || 0);
        const pct = Math.min(100, (s / Math.max(ph.cap_cu, 1)) * 100);
        const col = pct > 90 ? "#f87171" : pct > 65 ? "#fbbf24" : "#38bdf8";
        return `
          <div class="bar-row">
            <span>${esc(ph.label)}</span>
            <div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%;background:${col}"></div></div>
            <span class="num">${s.toFixed(1)}/${ph.cap_cu}</span>
          </div>`;
      })
      .join("");
    $("cuBudgetBody").innerHTML = `
      <div class="bar-list">${phaseRows}</div>
      <div class="muted-note" style="margin-top:10px;">Total spent logged in <code>runs/b1/cu_ledger.jsonl</code>: <strong>${spent.toFixed(2)} CU</strong> (${((100 * spent) / cap).toFixed(1)}% of ${cap} CU cap).</div>`;
  }

  // Populate log selector
  const logSel = $("logFileSelect");
  const logs = cs.logs || [];
  const sig = logs.map((l) => l.path).join(",");
  if (logSel.dataset.sig !== sig) {
    logSel.dataset.sig = sig;
    logSel.innerHTML = logs.length
      ? logs.map((l) => `<option value="${esc(l.path)}">${esc(l.path)} (${(l.size / 1024).toFixed(1)} KB)</option>`).join("")
      : `<option value="">No .log files in runs/</option>`;
    if (!state.selectedLogPath || !logs.some((l) => l.path === state.selectedLogPath)) {
      state.selectedLogPath = logs[0]?.path || "";
      state.logOffset = null;
      state.logLines = [];
    }
    if (state.selectedLogPath) logSel.value = state.selectedLogPath;
  }
}

async function pollLogTail() {
  if (!state.selectedLogPath) return;
  const offParam = state.logOffset === null ? "" : `&offset=${state.logOffset}`;
  const resp = await fetch(`/api/logs/tail?path=${encodeURIComponent(state.selectedLogPath)}${offParam}&max_bytes=65536`);
  if (!resp.ok) return;
  const data = await resp.json();
  if (data.reset || state.logOffset === null) {
    state.logLines = data.lines || [];
  } else if (data.lines?.length) {
    state.logLines.push(...data.lines);
    if (state.logLines.length > 2000) state.logLines = state.logLines.slice(-2000);
  }
  state.logOffset = data.offset;
  $("logMeta").textContent = `${(data.size / 1024).toFixed(1)} KB · ${state.logLines.length} lines`;
  renderLogLines();
}

function renderLogLines() {
  const viewer = $("logViewer");
  const filt = $("logFilterInput").value.trim();
  let re = null;
  if (filt) {
    try { re = new RegExp(filt, "i"); } catch { re = null; }
  }
  const filtered = re ? state.logLines.filter((ln) => re.test(ln)) : state.logLines;
  viewer.innerHTML =
    filtered
      .map((ln) => {
        const cls = /error|traceback|failed|exception|cu guard error/i.test(ln)
          ? "log-line-err"
          : /\[GateB1\/|=== |\[remote\]/i.test(ln)
            ? "log-line-stage"
            : /passed|READY|GO|Verified/i.test(ln)
              ? "log-line-ok"
              : "";
        return cls ? `<span class="${cls}">${esc(ln)}</span>` : esc(ln);
      })
      .join("\n") || "Waiting for log output…";
  if ($("logAutoScroll").checked) viewer.scrollTop = viewer.scrollHeight;
}

/* ==================== GLOBAL LOOP & EVENT WIRING ==================== */
async function refreshActive(force = false) {
  if (state.inFlight && !force) return;
  if (document.hidden && !force) {
    $("globalStatus").textContent = "Paused (tab hidden)";
    return;
  }
  state.inFlight = true;
  try {
    // Always keep live Colab indicator fresh lightly
    if (state.activeTab === "b1") {
      await refreshB1(force);
      await refreshColab(false);
    } else if (state.activeTab === "rlvr") {
      await refreshRlvr(force);
    } else {
      await refreshColab(force);
    }
    $("globalStatus").textContent = `Updated ${new Date().toLocaleTimeString()}`;
  } catch (err) {
    $("globalStatus").textContent = `Error: ${err.message || err}`;
  } finally {
    state.inFlight = false;
  }
}

function switchTab(tab) {
  state.activeTab = tab;
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    const on = btn.dataset.tab === tab;
    btn.classList.toggle("active", on);
    btn.setAttribute("aria-selected", on ? "true" : "false");
  });
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `panel-${tab}`));
  refreshActive(true);
}

// Wire controls
document.querySelectorAll(".tab-btn").forEach((b) => (b.onclick = () => switchTab(b.dataset.tab)));
$("toggleBtn").onclick = () => {
  state.paused = !state.paused;
  $("toggleBtn").textContent = state.paused ? "Resume" : "Pause";
  $("globalStatus").textContent = state.paused ? "Paused" : "Resuming…";
};
$("refreshBtn").onclick = () => refreshActive(true);

$("b1DatasetSelect").onchange = (e) => {
  state.b1DatasetHash = e.target.value;
  state.b1PairsData = null;
  state.b1SelectedRoot = null;
  state.b1PairPage = 0;
  refreshB1(true);
};
$("b1SplitSelect").onchange = (e) => {
  state.b1Split = e.target.value;
  state.b1PairPage = 0;
  state.b1SelectedRoot = null;
  loadB1Pairs();
};
$("b1KindSelect").onchange = () => { state.b1PairPage = 0; loadB1Pairs(); };
$("b1ShapeSelect").onchange = () => { state.b1PairPage = 0; loadB1Pairs(); };
$("b1DisjointOnly").onchange = () => { state.b1PairPage = 0; loadB1Pairs(); };
$("b1PredRunSelect").onchange = () => loadB1Pairs();
$("b1PairSearch").oninput = () => { state.b1PairPage = 0; loadB1Pairs(); };
$("b1PagePrev").onclick = () => { if (state.b1PairPage > 0) { state.b1PairPage--; loadB1Pairs(); } };
$("b1PageNext").onclick = () => { state.b1PairPage++; loadB1Pairs(); };

$("runSelect").onchange = (e) => {
  state.rlvrCurrentRun = e.target.value;
  state.rlvrMediaSig = "";
  refreshRlvr(true);
};
$("compareSelect").onchange = (e) => {
  state.rlvrCompareRun = e.target.value;
  refreshRlvr(true);
};
$("emaToggle").onchange = (e) => {
  state.rlvrEma = e.target.checked;
  refreshRlvr(true);
};

$("logFileSelect").onchange = (e) => {
  state.selectedLogPath = e.target.value;
  state.logOffset = null;
  state.logLines = [];
  pollLogTail();
};
$("logFilterInput").oninput = () => renderLogLines();

document.addEventListener("visibilitychange", () => {
  if (!document.hidden && !state.paused) refreshActive(false);
});

refreshActive(true);
setInterval(() => {
  if (!state.paused && !document.hidden) refreshActive(false);
}, 3000);
