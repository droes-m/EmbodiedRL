"""Zero-dependency local live dashboard for EmbodiedRL (RLVR + Gate B1 + live Colab monitor)."""

from __future__ import annotations

import errno
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from typing import Any
import urllib.parse

import yaml

from embodied_rl.tracking.dashboard_b1 import (
    StatCache,
    build_b1_overview,
    build_colab_status,
    get_b1_dataset_detail,
    get_b1_pair_detail,
    get_b1_training_run_detail,
    list_b1_pairs,
    render_b1_clip_png,
    tail_log_file,
)


STATIC_DIR = Path(__file__).resolve().parent / "static"
_RLVR_CACHE = StatCache(max_entries=128)
_ROLLOUT_ERR_CACHE: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}

_MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".gif": "image/gif",
    ".json": "application/json; charset=utf-8",
}


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer with fast port reuse and daemon threads so Ctrl+C never stalls."""

    allow_reuse_address = True
    daemon_threads = True


def _list_runs(runs_dir: Path) -> list[str]:
    if not runs_dir.exists():
        return []
    dirs = [p for p in runs_dir.iterdir() if p.is_dir() and (p / "metrics.jsonl").exists()]
    dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return [p.name for p in dirs]


def _list_runs_meta(runs_dir: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for name in _list_runs(runs_dir):
        rdir = runs_dir / name
        metrics = _RLVR_CACHE.read_jsonl(rdir / "metrics.jsonl")
        cfg = _RLVR_CACHE.read_yaml(rdir / "config.yaml") if (rdir / "config.yaml").exists() else {}
        last = metrics[-1] if metrics else {}
        val_rows = [r for r in metrics if r.get("val_success_rate") is not None]
        last_val = val_rows[-1] if val_rows else {}
        backend = str((cfg or {}).get("backend") or ("torch" if "colab" in name.lower() else "mlx"))
        out.append(
            {
                "name": name,
                "steps": len(metrics),
                "last_step": last.get("step"),
                "mean_reward": last.get("mean_reward"),
                "val_success_rate": last_val.get("val_success_rate"),
                "backend": backend,
                "mtime": rdir.stat().st_mtime,
            }
        )
    return out


def _is_infra_error(label: str, msg: str) -> bool:
    return (
        "PermissionError" in label
        or "PermissionError" in msg
        or "Operation not permitted" in msg
        or "dist-packages" in msg
        or "site-packages" in msg
        or label == "sandbox_error"
    )


def _summarize_rollouts_cached(rollouts_path: Path) -> tuple[bool, dict[str, int], dict[str, str], list[str]]:
    """Stat-cached parser for multi-MB `rollouts.jsonl` so 3s polling does zero redundant disk/JSON work."""
    if not rollouts_path.exists():
        return False, {}, {}, []
    try:
        st = rollouts_path.stat()
    except OSError:
        return False, {}, {}, []
    key = str(rollouts_path.resolve())
    sig = (st.st_mtime_ns, st.st_size)
    hit = _ROLLOUT_ERR_CACHE.get(key)
    if hit is not None and hit[0] == sig:
        d = hit[1]
        return d["used"], dict(d["counts"]), dict(d["samples"]), list(d["warnings"])

    counts: dict[str, int] = {}
    samples: dict[str, str] = {}
    warnings: list[str] = []
    used = False
    try:
        with rollouts_path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                used = True
                if not rec.get("valid", True):
                    msg = str(rec.get("error_message") or "")
                    head = msg.split(":", 1)[0].split(" ", 1)[0].strip() if msg else ""
                    label = (
                        head
                        if (head.endswith("Error") or head.endswith("Exception"))
                        else str(rec.get("error_type") or "unknown_error")
                    )
                    counts[label] = counts.get(label, 0) + 1
                    if label not in samples and msg:
                        samples[label] = msg[:160]
                    if _is_infra_error(label, msg):
                        w = f"{label}: {msg[:160]}"
                        if w not in warnings:
                            warnings.append(w)
    except OSError:
        pass

    if len(_ROLLOUT_ERR_CACHE) >= 32:
        _ROLLOUT_ERR_CACHE.pop(next(iter(_ROLLOUT_ERR_CACHE)), None)
    _ROLLOUT_ERR_CACHE[key] = (
        sig,
        {"used": used, "counts": counts, "samples": samples, "warnings": warnings},
    )
    return used, dict(counts), dict(samples), list(warnings)


def _summarize_errors(run_dir: Path, metrics: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate crash types and sandbox/infra warnings from metrics.jsonl and stat-cached rollouts.jsonl."""
    used_rollouts, counts, samples, warnings = _summarize_rollouts_cached(run_dir / "rollouts.jsonl")

    for m in metrics:
        for w in m.get("sandbox_warnings") or []:
            ws = str(w)
            if ws not in warnings:
                warnings.append(ws)
        if not used_rollouts:
            for label, cnt in (m.get("error_counts") or {}).items():
                counts[label] = counts.get(label, 0) + int(cnt)

    top_errors = [
        {
            "label": lbl,
            "count": cnt,
            "sample": samples.get(lbl, ""),
            "is_infra": _is_infra_error(lbl, samples.get(lbl, "")),
        }
        for lbl, cnt in sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:10]
    ]
    return {
        "total_crashes": sum(counts.values()),
        "top_errors": top_errors,
        "sandbox_warnings": warnings[:6],
    }


def _load_run_payload(run_dir: Path) -> dict[str, Any]:
    metrics = _RLVR_CACHE.read_jsonl(run_dir / "metrics.jsonl")
    media_manifest = run_dir / "eval_media" / "manifest.jsonl"
    raw_media = _RLVR_CACHE.read_jsonl(media_manifest) if media_manifest.exists() else []
    eval_media: list[dict[str, Any]] = []
    for item in raw_media:
        fname = item.get("file")
        if not fname:
            continue
        gif_path = run_dir / "eval_media" / str(fname)
        if gif_path.exists():
            row = dict(item)
            row["mtime"] = int(gif_path.stat().st_mtime)
            eval_media.append(row)

    best_controller = _RLVR_CACHE.read_json(run_dir / "best_controller.json")
    cfg = _RLVR_CACHE.read_yaml(run_dir / "config.yaml") if (run_dir / "config.yaml").exists() else None
    error_summary = _summarize_errors(run_dir, metrics)

    # Detect accelerator label cleanly (avoid showing "Peak Metal RAM" for CUDA runs!)
    backend = str((cfg or {}).get("backend") or ("torch" if "colab" in run_dir.name.lower() else "mlx"))
    mem_label = "Peak CUDA VRAM" if backend == "torch" else "Peak Metal RAM"

    return {
        "name": run_dir.name,
        "backend": backend,
        "memory_label": mem_label,
        "config": cfg if isinstance(cfg, dict) else None,
        "metrics": metrics,
        "eval_media": eval_media,
        "best_controller": best_controller,
        "error_summary": error_summary,
    }


def _resolve_data_root(runs_root: Path, data_dir: Path | None) -> Path:
    if data_dir is not None:
        return data_dir.resolve()
    sibling = (runs_root.parent / "data").resolve()
    if sibling.exists():
        return sibling
    return Path("data").resolve()


def create_dashboard_server(
    runs_dir: Path,
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    data_dir: Path | None = None,
    auto_port: bool = False,
) -> tuple[ReusableThreadingHTTPServer, Path, Path]:
    """Construct and bind the dashboard HTTP server (separated from serve_forever for clean testing)."""
    runs_root = runs_dir.resolve()
    data_root = _resolve_data_root(runs_root, data_dir)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def _send_bytes(
            self,
            content: bytes,
            content_type: str,
            status: int = 200,
            *,
            cache_control: str = "no-store",
            etag: str | None = None,
        ) -> None:
            try:
                if etag and self.headers.get("If-None-Match") == etag and status == 200:
                    self.send_response(304)
                    self.send_header("ETag", etag)
                    self.send_header("Cache-Control", cache_control)
                    self.end_headers()
                    return
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(content)))
                self.send_header("Cache-Control", cache_control)
                if etag:
                    self.send_header("ETag", etag)
                self.end_headers()
                self.wfile.write(content)
            except (BrokenPipeError, ConnectionResetError):
                return

        def _send_json(self, obj: Any, status: int = 200, *, use_etag: bool = True) -> None:
            raw = json.dumps(_sanitize_json(obj), allow_nan=False).encode("utf-8")
            etag = f'"{hashlib.md5(raw).hexdigest()}"' if (use_etag and status == 200) else None
            self._send_bytes(raw, "application/json; charset=utf-8", status=status, cache_control="no-cache", etag=etag)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            # Static frontend assets
            if path == "/" or path == "/index.html":
                f = STATIC_DIR / "index.html"
                if not f.exists():
                    self._send_bytes(b"Dashboard static assets missing", "text/plain", status=500)
                    return
                self._send_bytes(f.read_bytes(), "text/html; charset=utf-8", cache_control="no-cache")
                return

            if path.startswith("/static/"):
                rel = urllib.parse.unquote(path[len("/static/") :])
                target = (STATIC_DIR / rel).resolve()
                if not target.is_relative_to(STATIC_DIR.resolve()) or not target.is_file():
                    self._send_bytes(b"Not found", "text/plain", status=404)
                    return
                mime = _MIME_TYPES.get(target.suffix.lower(), "application/octet-stream")
                self._send_bytes(target.read_bytes(), mime, cache_control="no-cache")
                return

            # --- RLVR APIs ---
            if path == "/api/runs":
                self._send_json(_list_runs(runs_root))
                return

            if path == "/api/runs_meta":
                self._send_json(_list_runs_meta(runs_root))
                return

            if path == "/api/run":
                name = qs.get("name", [""])[0]
                target = (runs_root / name).resolve()
                if not name or not target.is_relative_to(runs_root) or not target.is_dir() or not (target / "metrics.jsonl").exists():
                    self._send_json({"error": "not found"}, status=404, use_etag=False)
                    return
                self._send_json(_load_run_payload(target))
                return

            if path.startswith("/media/"):
                parts = path[len("/media/") :].split("/", 1)
                if len(parts) != 2:
                    self._send_bytes(b"Not found", "text/plain", status=404)
                    return
                run_name, filename = urllib.parse.unquote(parts[0]), urllib.parse.unquote(parts[1])
                expected_dir = (runs_root / run_name / "eval_media").resolve()
                gif_path = (expected_dir / filename).resolve()
                if not expected_dir.is_relative_to(runs_root) or not gif_path.is_relative_to(expected_dir) or not gif_path.is_file():
                    self._send_bytes(b"Not found", "text/plain", status=404)
                    return
                self._send_bytes(
                    gif_path.read_bytes(),
                    "image/gif",
                    cache_control="public, max-age=31536000, immutable",
                )
                return

            # --- Gate B1 Scientific APIs ---
            if path == "/api/b1/overview":
                self._send_json(build_b1_overview(runs_root, data_root))
                return

            if path == "/api/b1/dataset":
                ds_hash = qs.get("hash", [""])[0]
                if not ds_hash:
                    self._send_json({"error": "missing hash"}, status=400, use_etag=False)
                    return
                detail = get_b1_dataset_detail(runs_root, data_root, ds_hash)
                if detail is None:
                    self._send_json({"error": "dataset not found"}, status=404, use_etag=False)
                    return
                self._send_json(detail)
                return

            if path == "/api/b1/pairs":
                ds_hash = qs.get("hash", [""])[0]
                split_name = qs.get("split", ["dev"])[0]
                page = int(qs.get("page", ["0"])[0] or 0)
                limit = int(qs.get("limit", ["40"])[0] or 40)
                pair_kind = qs.get("kind", ["all"])[0]
                shape = qs.get("shape", ["all"])[0]
                disjoint_only = qs.get("disjoint", ["0"])[0] in ("1", "true", "True")
                search = qs.get("q", [""])[0]
                run_rel = qs.get("run", [""])[0] or None
                res = list_b1_pairs(
                    runs_root,
                    data_root,
                    ds_hash,
                    split_name,
                    page=page,
                    limit=limit,
                    pair_kind=pair_kind,
                    shape=shape,
                    disjoint_only=disjoint_only,
                    search=search,
                    run_rel=run_rel,
                )
                if res is None:
                    self._send_json({"error": "pairs not found"}, status=404, use_etag=False)
                    return
                self._send_json(res)
                return

            if path == "/api/b1/pair":
                ds_hash = qs.get("hash", [""])[0]
                split_name = qs.get("split", ["dev"])[0]
                root_id = qs.get("root_id", [""])[0]
                run_rel = qs.get("run", [""])[0] or None
                res = get_b1_pair_detail(runs_root, data_root, ds_hash, split_name, root_id, run_rel=run_rel)
                if res is None:
                    self._send_json({"error": "pair not found"}, status=404, use_etag=False)
                    return
                self._send_json(res)
                return

            if path.startswith("/api/b1/clip/"):
                # /api/b1/clip/<hash>/<split>/<history_id>/<frame_spec>.png?mode=full
                parts = [urllib.parse.unquote(p) for p in path[len("/api/b1/clip/") :].split("/")]
                if len(parts) != 4 or not parts[3].endswith(".png"):
                    self._send_bytes(b"Bad clip path", "text/plain", status=400)
                    return
                ds_hash, split_name, history_id, frame_png = parts
                frame_spec = frame_png[:-4]
                clip_mode = qs.get("mode", ["full"])[0]
                png_bytes = render_b1_clip_png(
                    data_root,
                    ds_hash,
                    split_name,
                    history_id,
                    frame_spec,
                    clip_mode=clip_mode,
                )
                if png_bytes is None:
                    self._send_bytes(b"Clip frame not found", "text/plain", status=404)
                    return
                self._send_bytes(
                    png_bytes,
                    "image/png",
                    cache_control="public, max-age=31536000, immutable",
                )
                return

            if path == "/api/b1/run":
                rel = qs.get("path", [""])[0]
                if not rel:
                    self._send_json({"error": "missing path"}, status=400, use_etag=False)
                    return
                res = get_b1_training_run_detail(runs_root, rel)
                if res is None:
                    self._send_json({"error": "run not found"}, status=404, use_etag=False)
                    return
                self._send_json(res)
                return

            # --- Colab & Live Logs APIs ---
            if path == "/api/colab/status":
                self._send_json(build_colab_status(runs_root))
                return

            if path == "/api/logs/tail":
                rel = qs.get("path", [""])[0]
                off_s = qs.get("offset", [""])[0]
                max_b = int(qs.get("max_bytes", ["65536"])[0] or 65536)
                offset = int(off_s) if off_s != "" else None
                res = tail_log_file(runs_root, rel, offset=offset, max_bytes=max_b)
                if res is None:
                    self._send_json({"error": "log not found"}, status=404, use_etag=False)
                    return
                self._send_json(res, use_etag=False)
                return

            self._send_bytes(b"Not found", "text/plain", status=404)

    # Bind with optional --auto-port fallback on EADDRINUSE
    last_err: OSError | None = None
    attempts = range(port, port + 15) if (auto_port and port > 0) else [port]
    for try_port in attempts:
        try:
            server = ReusableThreadingHTTPServer((host, try_port), Handler)
            return server, runs_root, data_root
        except OSError as exc:
            last_err = exc
            if exc.errno != errno.EADDRINUSE or not auto_port:
                raise
    assert last_err is not None
    raise last_err


def _sanitize_json(obj: Any) -> Any:
    """Replace non-finite floats (NaN/Inf) with None so browser JSON.parse never fails."""
    if isinstance(obj, float):
        return obj if (obj == obj and obj not in (float("inf"), float("-inf"))) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


def serve_dashboard(
    runs_dir: Path,
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    data_dir: Path | None = None,
    auto_port: bool = False,
) -> None:
    """Start the local HTTP dashboard server."""
    try:
        server, runs_root, data_root = create_dashboard_server(
            runs_dir,
            host=host,
            port=port,
            data_dir=data_dir,
            auto_port=auto_port,
        )
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE:
            raise SystemExit(
                f"Port {port} is already in use on {host}. "
                f"Pass --auto-port or --port {port + 1} (or stop the existing dashboard process)."
            ) from exc
        raise
    bound_port = server.server_address[1]
    print(
        f"EmbodiedRL Live Dashboard running at http://{host}:{bound_port} "
        f"(runs_dir={runs_root}, data_dir={data_root})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
