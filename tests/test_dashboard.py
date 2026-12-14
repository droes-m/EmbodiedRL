"""End-to-end HTTP, caching, Gate B1 visualizer, and live log-tailing tests for the EmbodiedRL dashboard."""

from __future__ import annotations

import io
import json
from pathlib import Path
import pytest

from embodied_rl.tracking.dashboard import create_dashboard_server
from embodied_rl.tracking.dashboard_b1 import evaluate_b1_gates


class _InMemorySocket:
    """Zero-network socket stub so HTTP handler tests run cleanly in network-isolated sandboxes."""

    def __init__(self, raw_request: bytes) -> None:
        self._rfile = io.BytesIO(raw_request)
        self._wfile = io.BytesIO()

    def makefile(self, mode: str, *args, **kwargs):
        return self._rfile if "r" in mode else self._wfile

    def sendall(self, data: bytes) -> None:
        self._wfile.write(data)

    def close(self) -> None:
        pass


def _dispatch_get(server, path: str, headers: dict[str, str] | None = None) -> tuple[int, dict[str, str], bytes]:
    hdr_lines = "".join(f"{k}: {v}\r\n" for k, v in (headers or {}).items())
    raw_req = f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n{hdr_lines}\r\n".encode("utf-8")
    sock = _InMemorySocket(raw_req)
    server.RequestHandlerClass(sock, ("127.0.0.1", 0), server)
    raw_resp = sock._wfile.getvalue()
    head, _, body = raw_resp.partition(b"\r\n\r\n")
    lines = head.decode("iso-8859-1").split("\r\n")
    status = int(lines[0].split(" ", 2)[1])
    resp_headers: dict[str, str] = {}
    for ln in lines[1:]:
        if ":" in ln:
            k, v = ln.split(":", 1)
            resp_headers[k.strip()] = v.strip()
    return status, resp_headers, body


import numpy as np

def _make_fixture_workspace(tmp_path: Path) -> tuple[Path, Path]:
    runs_dir = tmp_path / "runs"
    data_dir = tmp_path / "data"
    runs_dir.mkdir()
    data_dir.mkdir()

    # 1) RLVR run with NaN metric, config.yaml (torch), eval GIF, and rollouts.jsonl
    rl_run = runs_dir / "20261214_colab_test"
    (rl_run / "eval_media").mkdir(parents=True)
    (rl_run / "config.yaml").write_text("backend: torch\nmodel: Qwen/Qwen3-4B\nturns: 3\n", encoding="utf-8")
    (rl_run / "metrics.jsonl").write_text(
        json.dumps({"step": 0, "mean_reward": 0.4, "kl": 0.002, "grad_norm": 0.8, "valid_rate": 0.75, "peak_metal_gb": 10.2})
        + "\n"
        + json.dumps({"step": 1, "mean_reward": float("nan"), "val_mean_reward": 0.9, "val_success_rate": 0.5, "repair_rate": 0.6})
        + "\n",
        encoding="utf-8",
    )
    (rl_run / "rollouts.jsonl").write_text(
        json.dumps({"valid": False, "error_type": "SyntaxError", "error_message": "SyntaxError: bad indent"}) + "\n",
        encoding="utf-8",
    )
    # Minimal 1x1 GIF header
    gif_bytes = b"GIF89a\x01\x00\x01\x00\x80\x00\x00\x00\x00\x00\xff\xff\xff!\xf9\x04\x01\x00\x00\x00\x00,\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02D\x01\x00;"
    (rl_run / "eval_media" / "step0.gif").write_bytes(gif_bytes)
    (rl_run / "eval_media" / "manifest.jsonl").write_text(
        json.dumps({"step": 0, "task_id": "arm3d_reach_0", "file": "step0.gif", "reward": 1.2, "success": True}) + "\n",
        encoding="utf-8",
    )

    # 2) Gate B1 dataset with identical t=0 clips, labels, audit_dev.json, and rescued Colab probe/smoke
    ds_hash = "932a8ea02942"
    sp_dir = data_dir / "b1" / ds_hash / "splits" / "dev"
    (sp_dir / "clips").mkdir(parents=True)
    (data_dir / "b1" / ds_hash / "config_snapshot.yaml").write_text(
        "video:\n  history_frames: 8\n  history_hz: 100\n  img_size: 32\n  history_times_ms: [-70,-60,-50,-40,-30,-20,-10,0]\n",
        encoding="utf-8",
    )
    frames_pos = np.zeros((8, 32, 32, 3), dtype=np.uint8)
    frames_neg = np.zeros((8, 32, 32, 3), dtype=np.uint8)
    # Earlier frames differ, t=0 final frame is byte-identical!
    frames_pos[0, 5:10, 5:10, 0] = 240
    frames_neg[0, 20:25, 5:10, 0] = 240
    frames_pos[-1, 14:18, 14:18, :] = 200
    frames_neg[-1, 14:18, 14:18, :] = 200
    tms = np.asarray([-70, -60, -50, -40, -30, -20, -10, 0], dtype=np.int32)
    np.savez(sp_dir / "clips" / "dev_lat_00000_pos.npz", frames=frames_pos, times_ms=tms)
    np.savez(sp_dir / "clips" / "dev_lat_00000_neg.npz", frames=frames_neg, times_ms=tms)

    offsets = list(range(-144, 145, 6))
    s_pos_up = [i in (30, 31, 32) for i in range(49)]
    s_pos_lo = [i in (35, 36) for i in range(49)]
    s_neg_up = [i in (10, 11, 12) for i in range(49)]
    s_neg_lo = [i in (15, 16) for i in range(49)]
    (sp_dir / "manifest.jsonl").write_text(
        json.dumps({"root_id": "dev_lat_00000", "variant": "pos", "history_id": "dev_lat_00000_pos", "clip_file": "clips/dev_lat_00000_pos.npz", "clip_hash": "aaa"})
        + "\n"
        + json.dumps({"root_id": "dev_lat_00000", "variant": "neg", "history_id": "dev_lat_00000_neg", "clip_file": "clips/dev_lat_00000_neg.npz", "clip_hash": "bbb"})
        + "\n",
        encoding="utf-8",
    )
    (sp_dir / "labels.jsonl").write_text(
        json.dumps({
            "root_id": "dev_lat_00000", "variant": "pos", "pair_kind": "lateral", "shape_name": "id_block",
            "history_id": "dev_lat_00000_pos",
            "hidden_state": {"y": 0.01, "vy": 0.25, "theta": 0.5, "omega": 1.1},
            "obs_labels": {"moving_up": True, "fast_speed": True, "rotating_cw": False},
            "action_offsets_mm": offsets,
            "action_success": [s_pos_up, s_pos_lo],
            "action_crossed": [True] * 49,
            "action_cross_y_m": [0.02] * 49,
            "action_cross_time_ms": [410.0] * 49,
        })
        + "\n"
        + json.dumps({
            "root_id": "dev_lat_00000", "variant": "neg", "pair_kind": "lateral", "shape_name": "id_block",
            "history_id": "dev_lat_00000_neg",
            "hidden_state": {"y": 0.01, "vy": -0.25, "theta": 0.5, "omega": 1.1},
            "obs_labels": {"moving_up": False, "fast_speed": True, "rotating_cw": False},
            "action_offsets_mm": offsets,
            "action_success": [s_neg_up, s_neg_lo],
            "action_crossed": [True] * 49,
            "action_cross_y_m": [-0.02] * 49,
            "action_cross_time_ms": [415.0] * 49,
        })
        + "\n",
        encoding="utf-8",
    )

    # Rescued Colab probe + smoke + live log + CU ledger
    rep_dir = runs_dir / "b1" / "b1_smoke_reports"
    rep_dir.mkdir(parents=True)
    (rep_dir / "vjepa_probe_dev.json").write_text(
        json.dumps({
            "dataset_dir": f"/content/EmbodiedRL/data/b1/{ds_hash}",
            "split": "dev",
            "d_vis": 1024,
            "n_visual_tokens": 144,
            "checkpoint_sha256": "a" * 64,
            "modes": {
                "full": {
                    "obs_direction": {"balanced_accuracy": 0.96},
                    "obs_direction_full_tokens": {"balanced_accuracy": 0.97},
                    "obs_speed": {"balanced_accuracy": 0.84},
                    "obs_rotation": {"balanced_accuracy": 0.81},
                    "action_ridge_probe": {"overall_success": 0.72},
                },
                "repeat_last": {"obs_direction": {"balanced_accuracy": 0.50}},
                "repeat_first": {"obs_direction": {"balanced_accuracy": 0.72}},
                "shuffle_frames": {"obs_direction": {"balanced_accuracy": 0.78}},
                "reverse_frames": {"obs_direction": {"balanced_accuracy": 0.95}},
            },
            "direction_gain_over_repeat_last_pp": 46.0,
            "direction_gain_over_repeat_first_pp": 24.0,
            "time_reversal_flip_check": {
                "summary_4d": {"flip_rate": 0.92, "reversed_matches_inverted_label_acc": 0.91},
                "full_144_tokens": {"flip_rate": 0.94, "reversed_matches_inverted_label_acc": 0.93},
            },
        }),
        encoding="utf-8",
    )
    (rep_dir / "status.json").write_text(
        json.dumps({"ok": True, "elapsed_seconds": 142.5, "max_runtime_s": 900, "stages_completed": ["unpack", "install", "probe_dev"]}),
        encoding="utf-8",
    )
    (runs_dir / "b1" / "colab_b1_smoke.log").write_text(
        "=== Provisioning Colab L4 ===\nNVIDIA L4, 23034 MiB\n[GateB1/encode:dev/full] 64/160 clips\n",
        encoding="utf-8",
    )
    (runs_dir / "b1" / "cu_ledger.jsonl").write_text(
        json.dumps({"phase": "week2", "cu_spent": 2.4, "session": "embodied_b1"}) + "\n",
        encoding="utf-8",
    )
    return runs_dir, data_dir


def test_dashboard_http_p0_p1_p2_and_security(tmp_path: Path) -> None:
    runs_dir, data_dir = _make_fixture_workspace(tmp_path)
    server, _, _ = create_dashboard_server(runs_dir, host="127.0.0.1", port=0, data_dir=data_dir)
    try:
        # 1) Static assets & traversal guard
        st, _, body = _dispatch_get(server, "/")
        assert st == 200 and b"EmbodiedRL" in body
        st, _, js = _dispatch_get(server, "/static/app.js")
        assert st == 200 and b"renderInteractiveChart" in js
        st, _, _ = _dispatch_get(server, "/static/../../pyproject.toml")
        assert st == 404

        # 2) RLVR APIs + ETag 304 + NaN sanitization + CUDA label + immutable GIF cache
        st, hdrs, raw = _dispatch_get(server, "/api/run?name=20261214_colab_test")
        assert st == 200 and "ETag" in hdrs
        payload = json.loads(raw.decode("utf-8"))
        assert payload["memory_label"] == "Peak CUDA VRAM"
        assert payload["metrics"][1]["mean_reward"] is None  # NaN sanitized cleanly
        assert payload["error_summary"]["total_crashes"] == 1

        st304, _, body304 = _dispatch_get(
            server, "/api/run?name=20261214_colab_test", headers={"If-None-Match": hdrs["ETag"]}
        )
        assert st304 == 304 and body304 == b""

        st, mhdrs, gif = _dispatch_get(server, "/media/20261214_colab_test/step0.gif")
        assert st == 200 and gif.startswith(b"GIF89a")
        assert "immutable" in mhdrs.get("Cache-Control", "")

        # 3) Gate B1 Overview + Rescued Probe Merge + GO Traffic Lights
        st, _, raw = _dispatch_get(server, "/api/b1/overview")
        assert st == 200
        ov = json.loads(raw.decode("utf-8"))
        assert ov["primary_hash"] == "932a8ea02942"
        g1 = next(g for g in ov["gates"] if g["id"] == "gate1_vjepa_probe")
        assert g1["status"] == "GO"

        # 4) P2 Pair Inspector + identical t=0 proof + PNG frame / ghost / diff / reverse_frames
        st, _, raw = _dispatch_get(server, "/api/b1/pairs?hash=932a8ea02942&split=dev&disjoint=1")
        assert st == 200
        pairs = json.loads(raw.decode("utf-8"))
        assert pairs["total"] == 1 and pairs["items"][0]["all_disjoint"] is True

        st, _, raw = _dispatch_get(server, "/api/b1/pair?hash=932a8ea02942&split=dev&root_id=dev_lat_00000")
        assert st == 200
        pdet = json.loads(raw.decode("utf-8"))
        assert pdet["t0_max_pixel_diff"] == 0
        assert pdet["full_clip_max_diff"] > 0

        for spec in ("0", "7", "ghost", "diff"):
            st, chdrs, png = _dispatch_get(
                server, f"/api/b1/clip/932a8ea02942/dev/dev_lat_00000_pos/{spec}.png?mode=reverse_frames"
            )
            assert st == 200 and png.startswith(b"\x89PNG")
            assert "immutable" in chdrs.get("Cache-Control", "")

        # 5) Colab status, 100 CU ledger, and incremental log tailing
        st, _, raw = _dispatch_get(server, "/api/colab/status")
        assert st == 200
        cs = json.loads(raw.decode("utf-8"))
        assert cs["cu_budget"]["spent_total_cu"] == pytest.approx(2.4)
        assert any(
            l["path"] == "b1/colab_b1_smoke.log" and l["live_stages"]["active_stage"] == "encode_dev"
            for l in cs["logs"]
        )

        st, _, raw = _dispatch_get(server, "/api/logs/tail?path=b1/colab_b1_smoke.log")
        assert st == 200
        t1 = json.loads(raw.decode("utf-8"))
        assert len(t1["lines"]) == 3
        with (runs_dir / "b1" / "colab_b1_smoke.log").open("a", encoding="utf-8") as f:
            f.write("[GateB1/colab] Done.\n")
        st, _, raw = _dispatch_get(server, f"/api/logs/tail?path=b1/colab_b1_smoke.log&offset={t1['offset']}")
        t2 = json.loads(raw.decode("utf-8"))
        assert t2["lines"] == ["[GateB1/colab] Done."]

        st, _, _ = _dispatch_get(server, "/api/logs/tail?path=../../pyproject.toml")
        assert st == 404
    finally:
        server.server_close()


def test_dashboard_auto_port_steps_around_busy_port(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    s1, _, _ = create_dashboard_server(runs_dir, host="127.0.0.1", port=0)
    busy_port = s1.server_address[1]
    try:
        s2, _, _ = create_dashboard_server(runs_dir, host="127.0.0.1", port=busy_port, auto_port=True)
        try:
            assert s2.server_address[1] > busy_port
        finally:
            s2.server_close()
    finally:
        s1.server_close()


def test_evaluate_b1_gates_kill_and_doubt_states() -> None:
    weak_probe = {
        "modes": {
            "full": {"obs_direction": {"balanced_accuracy": 0.74}, "obs_speed": {"balanced_accuracy": 0.55}, "obs_rotation": {"balanced_accuracy": 0.52}},
            "repeat_first": {"obs_direction": {"balanced_accuracy": 0.72}},
        },
        "time_reversal_flip_check": {"summary_4d": {"reversed_matches_inverted_label_acc": 0.51}},
    }
    gates = evaluate_b1_gates(None, weak_probe, [], [])
    g1 = next(g for g in gates if g["id"] == "gate1_vjepa_probe")
    assert g1["status"] == "KILL"
