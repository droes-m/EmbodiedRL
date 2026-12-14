"""Zero-dependency local live dashboard for EmbodiedRL training runs (auto-scaled SVG + GIFs)."""

from __future__ import annotations

import json
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>EmbodiedRL Live Dashboard</title>
<style>
  :root {
    --bg: #0b0f17; --card: #131a26; --border: #232f45;
    --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8;
    --green: #4ade80; --amber: #fbbf24; --red: #f87171;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", sans-serif;
         background: var(--bg); color: var(--text); padding: 18px 24px; }
  header { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
           gap: 12px; margin-bottom: 18px; border-bottom: 1px solid var(--border); padding-bottom: 12px; }
  h1 { margin: 0; font-size: 20px; letter-spacing: 0.2px; }
  .controls { display: flex; align-items: center; gap: 10px; }
  select, button { background: var(--card); color: var(--text); border: 1px solid var(--border);
                   border-radius: 6px; padding: 6px 10px; font-size: 13px; cursor: pointer; }
  .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
          gap: 10px; margin-bottom: 18px; }
  .kpi { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 12px; }
  .kpi .label { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.5px; }
  .kpi .val { font-size: 22px; font-weight: 600; margin-top: 4px; }
  .charts { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
            gap: 14px; margin-bottom: 20px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px; }
  .card h2 { margin: 0 0 10px 0; font-size: 14px; color: var(--muted); font-weight: 600;
             display: flex; justify-content: space-between; }
  .legend { display: flex; gap: 12px; font-size: 12px; font-weight: 400; }
  .dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 4px; }
  svg { width: 100%; height: 190px; display: block; }
  .media-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 12px; }
  .gif-card { background: #0d1320; border: 1px solid var(--border); border-radius: 8px; padding: 8px; }
  .gif-card img { width: 100%; border-radius: 6px; display: block; }
  .gif-meta { font-size: 12px; color: var(--muted); margin-top: 6px; display: flex; justify-content: space-between; }
  .badge-ok { color: var(--green); font-weight: 600; }
  .badge-fail { color: var(--amber); font-weight: 600; }
  .badge-err { color: var(--red); font-weight: 600; }
  .alert-banner { background: #3b1318; border: 1px solid var(--red); color: #fecaca;
                  border-radius: 8px; padding: 10px 14px; margin-bottom: 16px; font-size: 13px; display: none; }
  .err-table { width: 100%; border-collapse: collapse; font-size: 12px; }
  .err-table th, .err-table td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--border); }
  .err-table th { color: var(--muted); font-weight: 600; }
  pre { background: #0a0e16; border: 1px solid var(--border); border-radius: 8px; padding: 12px;
        overflow-x: auto; font-size: 12px; line-height: 1.45; max-height: 360px; }
</style>
</head>
<body>
<header>
  <h1>EmbodiedRL — Local Live Dashboard</h1>
  <div class="controls">
    <select id="runSelect"></select>
    <button id="toggleBtn">Pause</button>
    <span id="status" style="font-size:12px;color:var(--muted)">Loading...</span>
  </div>
</header>

<div class="alert-banner" id="sandboxAlert"></div>
<section class="kpis" id="kpis"></section>
<section class="charts" id="charts"></section>

<section class="card" style="margin-bottom:18px;" id="errorCard">
  <h2><span>Error &amp; Sandbox Health Breakdown</span><span id="errMeta"></span></h2>
  <div id="errBody" style="color:var(--muted);font-size:12px;">No crashes recorded.</div>
</section>

<section class="card" style="margin-bottom:18px;">
  <h2><span>Checkpoint Eval Rollouts (2D / 3D GIFs)</span><span id="gifCount"></span></h2>
  <div class="media-grid" id="mediaGrid"></div>
</section>

<section class="card">
  <h2><span>Latest Best Controller Code</span><span id="codeMeta"></span></h2>
  <pre id="bestCode">No rollouts yet.</pre>
</section>

<script>
let paused = false;
let currentRun = null;

document.getElementById("toggleBtn").onclick = () => {
  paused = !paused;
  document.getElementById("toggleBtn").textContent = paused ? "Resume" : "Pause";
};
document.getElementById("runSelect").onchange = (e) => {
  currentRun = e.target.value;
  refresh();
};

function renderChart(title, seriesList, yFmt = (v) => v.toFixed(2)) {
  const W = 500, H = 185, padL = 48, padR = 14, padT = 12, padB = 24;
  const allPts = seriesList.flatMap(s => s.points);
  if (!allPts.length) {
    return `<div class="card"><h2><span>${title}</span></h2><div style="color:var(--muted);font-size:12px;padding:30px 0;">Waiting for metrics...</div></div>`;
  }
  let xMin = Math.min(...allPts.map(p => p.x));
  let xMax = Math.max(...allPts.map(p => p.x));
  if (xMax === xMin) { xMin -= 1; xMax += 1; }
  let yMin = Math.min(...allPts.map(p => p.y));
  let yMax = Math.max(...allPts.map(p => p.y));
  if (yMax === yMin) { const d = Math.abs(yMin) * 0.1 + 0.1; yMin -= d; yMax += d; }
  else { const pad = (yMax - yMin) * 0.08; yMin -= pad; yMax += pad; }

  const sx = (x) => padL + ((x - xMin) / (xMax - xMin)) * (W - padL - padR);
  const sy = (y) => padT + (1 - (y - yMin) / (yMax - yMin)) * (H - padT - padB);

  let grid = "";
  for (let i = 0; i <= 4; i++) {
    const frac = i / 4;
    const yv = yMin + frac * (yMax - yMin);
    const yp = sy(yv);
    grid += `<line x1="${padL}" y1="${yp}" x2="${W - padR}" y2="${yp}" stroke="#1f293d" stroke-width="1"/>`;
    grid += `<text x="${padL - 6}" y="${yp + 4}" text-anchor="end" fill="#64748b" font-size="10">${yFmt(yv)}</text>`;
  }
  grid += `<text x="${padL}" y="${H - 5}" fill="#64748b" font-size="10">step ${Math.round(xMin)}</text>`;
  grid += `<text x="${W - padR}" y="${H - 5}" text-anchor="end" fill="#64748b" font-size="10">step ${Math.round(xMax)}</text>`;

  let paths = "";
  let legend = "";
  for (const s of seriesList) {
    if (!s.points.length) continue;
    const d = s.points.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ");
    paths += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2" />`;
    if (s.points.length <= 20) {
      for (const p of s.points) {
        paths += `<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="3" fill="${s.color}" />`;
      }
    }
    const last = s.points[s.points.length - 1].y;
    legend += `<span><i class="dot" style="background:${s.color}"></i>${s.label}: ${yFmt(last)}</span>`;
  }
  return `<div class="card"><h2><span>${title}</span><span class="legend">${legend}</span></h2><svg viewBox="0 0 ${W} ${H}">${grid}${paths}</svg></div>`;
}

async function refresh() {
  try {
    const runsResp = await fetch("/api/runs");
    const runs = await runsResp.json();
    const sel = document.getElementById("runSelect");
    const prevOpts = Array.from(sel.options).map(o => o.value).join(",");
    if (runs.join(",") !== prevOpts) {
      sel.innerHTML = runs.map(r => `<option value="${r}">${r}</option>`).join("");
      if (!currentRun || !runs.includes(currentRun)) currentRun = runs[0] || null;
      if (currentRun) sel.value = currentRun;
    }
    if (!currentRun) {
      document.getElementById("status").textContent = "No runs in runs/ yet.";
      return;
    }
    const resp = await fetch(`/api/run?name=${encodeURIComponent(currentRun)}`);
    const data = await resp.json();
    const rows = data.metrics || [];
    const last = rows[rows.length - 1] || {};
    const valRows = rows.filter(r => r.val_mean_reward !== undefined && r.val_mean_reward !== null);
    const lastVal = valRows[valRows.length - 1] || {};

    document.getElementById("status").textContent =
      `${rows.length} steps | updated ${new Date().toLocaleTimeString()}`;

    const kpis = [
      ["Step", last.step ?? "-"],
      ["Train Reward", last.mean_reward !== undefined ? last.mean_reward.toFixed(3) : "-"],
      ["Val Reward", lastVal.val_mean_reward !== undefined ? lastVal.val_mean_reward.toFixed(3) : "-"],
      ["Val Success", lastVal.val_success_rate !== undefined ? `${(100*lastVal.val_success_rate).toFixed(0)}%` : "-"],
      ["Valid Code %", last.valid_rate !== undefined ? `${(100*last.valid_rate).toFixed(0)}%` : "-"],
      ["Mean Tok / Trunc", last.mean_tokens !== undefined ? `${last.mean_tokens.toFixed(0)} (${(100*(last.truncated_rate||0)).toFixed(0)}%)` : "-"],
      ["Decode Speed", last.gen_tok_per_s !== undefined ? `${last.gen_tok_per_s.toFixed(1)} tok/s` : "-"],
      ["Peak Metal RAM", last.peak_metal_gb !== undefined ? `${last.peak_metal_gb.toFixed(2)} GB` : "-"],
    ];
    document.getElementById("kpis").innerHTML = kpis.map(
      ([l, v]) => `<div class="kpi"><div class="label">${l}</div><div class="val">${v}</div></div>`
    ).join("");

    const pts = (key) => rows.filter(r => r[key] !== undefined && r[key] !== null).map(r => ({x: r.step, y: r[key]}));
    document.getElementById("charts").innerHTML = [
      renderChart("Mean Reward (Train vs Val)", [
        {label: "train", color: "#38bdf8", points: pts("mean_reward")},
        {label: "val", color: "#4ade80", points: pts("val_mean_reward")},
      ], v => v.toFixed(3)),
      renderChart("Valid Rate & Success Rate", [
        {label: "train valid%", color: "#fbbf24", points: pts("valid_rate").map(p => ({x:p.x, y:100*p.y}))},
        {label: "val succ%", color: "#4ade80", points: pts("val_success_rate").map(p => ({x:p.x, y:100*p.y}))},
      ], v => `${v.toFixed(0)}%`),
      renderChart("KL Anchor & Grad Norm", [
        {label: "KL", color: "#c084fc", points: pts("kl")},
        {label: "grad_norm", color: "#f87171", points: pts("grad_norm")},
      ], v => v.toFixed(4)),
      renderChart("Step Latency (s) & Peak RAM (GB)", [
        {label: "step_s", color: "#38bdf8", points: pts("step_seconds")},
        {label: "peak_GB", color: "#fb923c", points: pts("peak_metal_gb")},
      ], v => v.toFixed(1)),
      renderChart("Completion Tokens & Truncated %", [
        {label: "mean_tok", color: "#38bdf8", points: pts("mean_tokens")},
        {label: "trunc%", color: "#f87171", points: pts("truncated_rate").map(p => ({x:p.x, y:100*p.y}))},
      ], v => v.toFixed(0)),
    ].join("");

    const esc = (s) => String(s || "").replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
    const errSummary = data.error_summary || {total_crashes: 0, top_errors: [], sandbox_warnings: []};
    const alertEl = document.getElementById("sandboxAlert");
    if (errSummary.sandbox_warnings && errSummary.sandbox_warnings.length) {
      alertEl.style.display = "block";
      alertEl.innerHTML = `<strong>SANDBOX / INFRA ALERT (${errSummary.sandbox_warnings.length} warning(s)):</strong> ` +
        errSummary.sandbox_warnings.slice(0, 2).map(w => `<code>${esc(w)}</code>`).join(" · ");
    } else {
      alertEl.style.display = "none";
    }
    document.getElementById("errMeta").textContent =
      errSummary.total_crashes ? `${errSummary.total_crashes} total crashes` : "0 crashes";
    if (errSummary.top_errors && errSummary.top_errors.length) {
      const rowsHtml = errSummary.top_errors.map(e => `
        <tr>
          <td class="${e.is_infra ? 'badge-err' : 'badge-fail'}">${esc(e.label)}</td>
          <td>${e.count}</td>
          <td style="color:var(--muted);font-family:monospace;">${esc(e.sample || "-")}</td>
        </tr>`).join("");
      document.getElementById("errBody").innerHTML =
        `<table class="err-table"><thead><tr><th>Error Type</th><th>Count</th><th>Sample</th></tr></thead><tbody>${rowsHtml}</tbody></table>`;
    } else {
      document.getElementById("errBody").innerHTML =
        `<span class="badge-ok">Clean run — no crashes recorded.</span>`;
    }

    const media = data.eval_media || [];
    document.getElementById("gifCount").textContent = `${media.length} clips`;
    document.getElementById("mediaGrid").innerHTML = media.slice().reverse().slice(0, 12).map(m => `
      <div class="gif-card">
        <img src="/media/${encodeURIComponent(currentRun)}/${encodeURIComponent(m.file)}?t=${m.mtime}" />
        <div class="gif-meta">
          <span>step ${m.step} · ${m.task_id}</span>
          <span class="${m.success ? 'badge-ok' : 'badge-fail'}">r=${m.reward.toFixed(2)}</span>
        </div>
      </div>
    `).join("") || `<div style="color:var(--muted);font-size:12px;">No eval GIFs rendered yet.</div>`;

    if (data.best_controller) {
      document.getElementById("codeMeta").textContent =
        `step ${data.best_controller.step} | reward=${data.best_controller.reward.toFixed(3)}`;
      document.getElementById("bestCode").textContent = data.best_controller.code;
    }
  } catch (err) {
    document.getElementById("status").textContent = `Error: ${err}`;
  }
}

refresh();
setInterval(() => { if (!paused) refresh(); }, 3000);
</script>
</body>
</html>
"""


def _list_runs(runs_dir: Path) -> list[str]:
    if not runs_dir.exists():
        return []
    dirs = [p for p in runs_dir.iterdir() if p.is_dir() and (p / "metrics.jsonl").exists()]
    dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return [p.name for p in dirs]


def _load_run_payload(run_dir: Path) -> dict:
    metrics_path = run_dir / "metrics.jsonl"
    metrics = []
    if metrics_path.exists():
        for line in metrics_path.read_text().splitlines():
            if line.strip():
                try:
                    metrics.append(json.loads(line))
                except json.JSONDecodeError:
                    pass

    media_manifest = run_dir / "eval_media" / "manifest.jsonl"
    eval_media = []
    if media_manifest.exists():
        for line in media_manifest.read_text().splitlines():
            if line.strip():
                try:
                    item = json.loads(line)
                    gif_path = run_dir / "eval_media" / item["file"]
                    if gif_path.exists():
                        item["mtime"] = int(gif_path.stat().st_mtime)
                        eval_media.append(item)
                except (json.JSONDecodeError, KeyError):
                    pass

    best_path = run_dir / "best_controller.json"
    best_controller = None
    if best_path.exists():
        try:
            best_controller = json.loads(best_path.read_text())
        except json.JSONDecodeError:
            pass

    error_summary = _summarize_errors(run_dir, metrics)

    return {
        "metrics": metrics,
        "eval_media": eval_media,
        "best_controller": best_controller,
        "error_summary": error_summary,
    }


def _summarize_errors(run_dir: Path, metrics: list[dict]) -> dict:
    """Aggregate crash types and sandbox/infra warnings from metrics.jsonl and rollouts.jsonl."""
    counts: dict[str, int] = {}
    samples: dict[str, str] = {}
    warnings: list[str] = []

    def _is_infra(label: str, msg: str) -> bool:
        return (
            "PermissionError" in label
            or "PermissionError" in msg
            or "Operation not permitted" in msg
            or "dist-packages" in msg
            or "site-packages" in msg
            or label == "sandbox_error"
        )

    rollouts_path = run_dir / "rollouts.jsonl"
    used_rollouts = False
    if rollouts_path.exists():
        for line in rollouts_path.read_text(errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            used_rollouts = True
            if not rec.get("valid", True):
                msg = str(rec.get("error_message") or "")
                head = msg.split(":", 1)[0].split(" ", 1)[0].strip() if msg else ""
                label = head if (head.endswith("Error") or head.endswith("Exception")) else str(rec.get("error_type") or "unknown_error")
                counts[label] = counts.get(label, 0) + 1
                if label not in samples and msg:
                    samples[label] = msg[:140]
                if _is_infra(label, msg):
                    w = f"{label}: {msg[:140]}"
                    if w not in warnings:
                        warnings.append(w)

    # Also incorporate per-step live-synced error_counts / sandbox_warnings from metrics.jsonl
    for m in metrics:
        for w in m.get("sandbox_warnings") or []:
            if w not in warnings:
                warnings.append(str(w))
        if not used_rollouts:
            for label, cnt in (m.get("error_counts") or {}).items():
                counts[label] = counts.get(label, 0) + int(cnt)

    top_errors = [
        {
            "label": lbl,
            "count": cnt,
            "sample": samples.get(lbl, ""),
            "is_infra": _is_infra(lbl, samples.get(lbl, "")),
        }
        for lbl, cnt in sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:8]
    ]
    return {
        "total_crashes": sum(counts.values()),
        "top_errors": top_errors,
        "sandbox_warnings": warnings[:5],
    }


def serve_dashboard(runs_dir: Path, host: str = "127.0.0.1", port: int = 8765) -> None:
    """Start the local HTTP dashboard server."""
    runs_root = runs_dir.resolve()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def _send_bytes(self, content: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/":
                self._send_bytes(DASHBOARD_HTML.encode("utf-8"), "text/html; charset=utf-8")
                return
            if parsed.path == "/api/runs":
                self._send_bytes(json.dumps(_list_runs(runs_root)).encode("utf-8"), "application/json")
                return
            if parsed.path == "/api/run":
                qs = urllib.parse.parse_qs(parsed.query)
                name = qs.get("name", [""])[0]
                target = (runs_root / name).resolve()
                if not name or target.parent != runs_root or not target.exists():
                    self._send_bytes(b'{"error":"not found"}', "application/json", status=404)
                    return
                payload = _load_run_payload(target)
                self._send_bytes(json.dumps(payload).encode("utf-8"), "application/json")
                return
            if parsed.path.startswith("/media/"):
                parts = parsed.path[len("/media/") :].split("/", 1)
                if len(parts) != 2:
                    self._send_bytes(b"Not found", "text/plain", status=404)
                    return
                run_name, filename = urllib.parse.unquote(parts[0]), urllib.parse.unquote(parts[1])
                gif_path = (runs_root / run_name / "eval_media" / filename).resolve()
                expected_dir = (runs_root / run_name / "eval_media").resolve()
                if gif_path.parent != expected_dir or not gif_path.exists():
                    self._send_bytes(b"Not found", "text/plain", status=404)
                    return
                self._send_bytes(gif_path.read_bytes(), "image/gif")
                return
            self._send_bytes(b"Not found", "text/plain", status=404)

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"EmbodiedRL Live Dashboard running at http://{host}:{port} (runs_dir={runs_root})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
