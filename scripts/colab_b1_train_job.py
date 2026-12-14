"""Remote Colab Pro L4 job script for Gate B1 Week 3 (`encode_benchmark`, `train`, `eval_semantic`).

Hardened after adversarial Week 3 audit:
  - Inserts `/content/EmbodiedRL/src` onto `sys.path` and `PYTHONPATH` immediately (prevents `.pth` kernel reload bug).
  - Expects Google Drive to be mounted via `colab drivemount` BEFORE `colab exec`; fails loudly if missing (never
    silently drops Drive persistence and loses caches/checkpoints!).
  - Streams subprocess stdout/stderr line-by-line to `sys.stdout` (Jupyter iopub) with a hard deadline watchdog so
    live progress and failure tracebacks always appear in `colab_b1_train.log` and `status.json`.
  - Only syncs newly created splits/feature shards back to Drive using non-destructive atomic file replacement.
"""

from collections import deque
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import traceback


VALID_PHASES = ("encode_benchmark", "train", "eval_semantic")
REMOTE_STATUS_PATH = Path("/content/b1_train_remote.status")
REMOTE_LOG_PATH = Path("/content/b1_train_remote.log")


def _write_remote_status(state: str, *, run_name: str, extra: str = "") -> None:
    line = f"{state} pid={os.getpid()} run={run_name}"
    if extra:
        line = f"{line} {extra}"
    try:
        tmp = REMOTE_STATUS_PATH.with_suffix(".status.tmp")
        tmp.write_text(line + "\n", encoding="utf-8")
        tmp.replace(REMOTE_STATUS_PATH)
    except OSError:
        pass


def _maybe_auto_unassign(*, auto_unassign: bool, drive_synced: bool, delay_s: float = 8.0) -> bool:
    if not auto_unassign:
        return False
    if not drive_synced:
        print(
            "[CU Guard] Skipping auto-unassign because Drive sync was NOT verified; fetch manually & stop VM.",
            flush=True,
        )
        return False
    print(f"[CU Guard] Drive sync verified. Waiting {delay_s:.0f}s to flush Drive before runtime.unassign()...", flush=True)
    time.sleep(delay_s)
    try:
        from google.colab import runtime  # type: ignore[import-not-found]

        print("[CU Guard] Calling google.colab.runtime.unassign() now (0 idle CUs).", flush=True)
        runtime.unassign()
        return True
    except Exception as exc:
        print(f"[CU Guard] Auto-unassign unavailable ({exc}); stop manually with `colab stop`.", flush=True)
        return False


def _run_guarded(cmd: list[str], *, env: dict[str, str], stage_timeout_s: int, deadline: float) -> None:
    """Stream child output live to Jupyter stdout with a hard deadline watchdog and tail error capture."""
    rem = deadline - time.monotonic()
    if rem <= 15.0:
        raise TimeoutError(f"Global runtime guard reached before stage: {' '.join(cmd)}")
    eff_timeout = min(float(stage_timeout_s), rem)
    print(f"[remote-b1-w3] (timeout={eff_timeout:.0f}s) $ {' '.join(cmd)}", flush=True)

    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        errors="replace",
    )
    timed_out = threading.Event()

    def _kill_on_timeout() -> None:
        timed_out.set()
        try:
            proc.terminate()
            time.sleep(3.0)
            if proc.poll() is None:
                proc.kill()
        except OSError:
            pass

    timer = threading.Timer(eff_timeout, _kill_on_timeout)
    timer.daemon = True
    timer.start()
    tail: deque[str] = deque(maxlen=40)
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            tail.append(line.rstrip())
        rc = proc.wait()
    finally:
        timer.cancel()

    if timed_out.is_set():
        raise TimeoutError(f"Stage timed out after {eff_timeout:.0f}s: {' '.join(cmd)}\nTail:\n" + "\n".join(tail))
    if rc != 0:
        raise RuntimeError(f"Stage exited with code {rc}: {' '.join(cmd)}\nTail:\n" + "\n".join(tail))


def _sync_tree_safe(src: Path, dst: Path, *, label: str) -> int:
    """Non-destructive incremental sync (copies only missing or size/mtime-changed files via atomic replace)."""
    if not src.exists():
        return 0
    dst.mkdir(parents=True, exist_ok=True)
    copied = 0
    for item in src.rglob("*"):
        rel = item.relative_to(src)
        target = dst / rel
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        s_st = item.stat()
        if target.exists():
            t_st = target.stat()
            if t_st.st_size == s_st.st_size and int(t_st.st_mtime) >= int(s_st.st_mtime):
                continue
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.parent / f".{target.name}.sync_tmp"
        shutil.copy2(item, tmp)
        tmp.replace(target)
        copied += 1
    if copied:
        print(f"[remote-b1-w3/drive] Synced {copied} file(s) ({label}): {src} -> {dst}", flush=True)
    return copied


def _snapshot_tree_mtimes(root: Path) -> dict[str, tuple[int, int]]:
    if not root.exists():
        return {}
    return {
        str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in root.rglob("*")
        if p.is_file()
    }


def _pack_reports(repo_dir: Path, run_dir: Path, status: dict) -> Path:
    out_tar = Path("/content/b1_train_reports.tar.gz")
    stage = Path("/content/b1_train_reports")
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    (stage / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")

    keep_exts = {".json", ".jsonl", ".md", ".yaml"}
    if run_dir.exists():
        for f in run_dir.rglob("*"):
            if f.is_file() and f.suffix.lower() in keep_exts and f.stat().st_size < 25 * 1024 * 1024:
                rel = f.relative_to(run_dir)
                dst = stage / "run" / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dst)

    for ds_dir in (repo_dir / "data" / "b1").glob("*"):
        if not ds_dir.is_dir():
            continue
        for pat in ("audit_*.json", "vjepa_probe_*.json", "benchmark_*.json"):
            for f in ds_dir.glob(pat):
                dst = stage / "dataset" / ds_dir.name / f.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dst)

    with tarfile.open(out_tar, "w:gz") as tf:
        tf.add(stage, arcname="b1_train_reports")
    return out_tar


def main() -> None:
    t0 = time.perf_counter()
    max_runtime_s = float(os.environ.get("B1_MAX_RUNTIME_S", "3600"))
    deadline = time.monotonic() + max_runtime_s

    phase = os.environ.get("B1_PHASE", "encode_benchmark").strip()
    if phase not in VALID_PHASES:
        raise ValueError(f"Invalid B1_PHASE='{phase}'; expected one of {VALID_PHASES}")

    variant = os.environ.get("B1_VARIANT", "b1.1").strip()
    clip_mode = os.environ.get("B1_CLIP_MODE", "full").strip()
    n_pairs = os.environ.get("B1_N_PAIRS", "250").strip()
    seed = os.environ.get("B1_SEED", "101").strip()
    max_epochs = os.environ.get("B1_MAX_EPOCHS", "3").strip()
    run_tests = os.environ.get("B1_RUN_TESTS", "1").strip() == "1"
    train_encode_modes = os.environ.get("B1_TRAIN_ENCODE_MODES", "full repeat_last repeat_first").split()
    val_encode_modes = os.environ.get(
        "B1_VAL_ENCODE_MODES", "full repeat_last repeat_first shuffle_frames reverse_frames"
    ).split()
    drive_root_str = os.environ.get("B1_DRIVE_CACHE_DIR", "").strip()
    run_name = os.environ.get("B1_RUN_NAME", f"{variant}_{clip_mode}_p{n_pairs}_s{seed}").strip()
    skip_untar = os.environ.get("B1_SKIP_UNTAR", "0").strip() == "1"
    auto_unassign = os.environ.get("B1_AUTO_UNASSIGN", "0").strip() == "1"

    repo_dir = Path("/content/EmbodiedRL")
    run_dir = repo_dir / "runs" / "b1" / run_name
    drive_root = Path(drive_root_str) if drive_root_str else None

    status: dict = {
        "ok": False,
        "phase": phase,
        "variant": variant,
        "clip_mode": clip_mode,
        "n_pairs": n_pairs,
        "seed": seed,
        "run_name": run_name,
        "max_runtime_s": max_runtime_s,
        "stages_completed": [],
        "error": None,
    }

    try:
        # Fail loudly BEFORE paying for install/compute if Drive cache was requested without `colab drivemount`!
        if drive_root is not None and not Path("/content/drive/MyDrive").exists():
            raise RuntimeError(
                f"B1_DRIVE_CACHE_DIR='{drive_root}' requested, but /content/drive/MyDrive is not mounted! "
                "Mount Drive via `colab drivemount -s <session> /content/drive` before `colab exec`."
            )

        repo_dir.mkdir(parents=True, exist_ok=True)
        _write_remote_status("RUNNING", run_name=run_name, extra=f"phase={phase} stage=unpack")
        if not skip_untar:
            _run_guarded(
                ["tar", "-xzf", "/content/embodied_rl_src.tar.gz", "-C", str(repo_dir)],
                env=os.environ.copy(),
                stage_timeout_s=60,
                deadline=deadline,
            )
        os.chdir(repo_dir)
        src_path = str(repo_dir / "src")
        if src_path not in sys.path:
            sys.path.insert(0, src_path)
        status["stages_completed"].append("unpack")

        env = os.environ.copy()
        env["MUJOCO_GL"] = "egl"
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONPATH"] = f"{src_path}:{env.get('PYTHONPATH', '')}".rstrip(":")

        _run_guarded(
            [sys.executable, "-m", "pip", "install", "-q", "mujoco", "peft", "accelerate", "safetensors", "pyyaml", "pytest", "timm", "einops"],
            env=env,
            stage_timeout_s=240,
            deadline=deadline,
        )
        _run_guarded(
            [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "."],
            env=env,
            stage_timeout_s=60,
            deadline=deadline,
        )
        status["stages_completed"].append("install")

        if run_tests:
            _run_guarded(
                [sys.executable, "-m", "pytest", "-q", "tests/test_b1_train_eval.py", "tests/test_b1_model.py"],
                env=env,
                stage_timeout_s=180,
                deadline=deadline,
            )
            status["stages_completed"].append("pytest")

        # Restore persistent Google Drive feature cache & checkpoints onto fast local /content disk
        if drive_root is not None and drive_root.exists():
            _sync_tree_safe(drive_root / "data_b1", repo_dir / "data" / "b1", label="Drive->Local data/b1")
            _sync_tree_safe(drive_root / "runs_b1" / run_name, run_dir, label=f"Drive->Local {run_name}")
            status["stages_completed"].append("drive_restore")

        from embodied_rl.b1.dataset import get_dataset_dir, load_b1_config

        cfg = load_b1_config("configs/gate_b1.yaml")
        ds_dir = get_dataset_dir(cfg)
        missing_splits = [sp for sp in ("train", "val") if not (ds_dir / "splits" / sp / "labels.jsonl").exists()]
        if missing_splits:
            _run_guarded(
                [sys.executable, "scripts/gate_b1.py", "collect", "--config", "configs/gate_b1.yaml", "--split", *missing_splits, "--workers", "4"],
                env=env,
                stage_timeout_s=900,
                deadline=deadline,
            )
            status["stages_completed"].append("collect_" + "_".join(missing_splits))
            if drive_root is not None:
                for sp in missing_splits:
                    _sync_tree_safe(
                        ds_dir / "splits" / sp,
                        drive_root / "data_b1" / ds_dir.name / "splits" / sp,
                        label=f"Local->Drive split/{sp}",
                    )

        # Snapshot existing feature shards so we ONLY sync back to Drive when new shards were actually encoded!
        feats_before = _snapshot_tree_mtimes(ds_dir / "features")
        if phase == "encode_benchmark":
            split_mode_plan = [("train", train_encode_modes), ("val", val_encode_modes)]
        else:
            split_mode_plan = [("train", [clip_mode]), ("val", [clip_mode])]

        for sp, modes in split_mode_plan:
            _run_guarded(
                [
                    sys.executable, "scripts/gate_b1.py", "encode",
                    "--config", "configs/gate_b1.yaml",
                    "--split", sp,
                    "--modes", *modes,
                    "--batch-size", "16",
                ],
                env=env,
                stage_timeout_s=1500,
                deadline=deadline,
            )
        status["stages_completed"].append("encode")

        feats_after = _snapshot_tree_mtimes(ds_dir / "features")
        if drive_root is not None and feats_after != feats_before:
            _sync_tree_safe(
                ds_dir / "features",
                drive_root / "data_b1" / ds_dir.name / "features",
                label="Local->Drive features",
            )

        if phase == "encode_benchmark":
            _run_guarded(
                [
                    sys.executable, "scripts/gate_b1.py", "benchmark",
                    "--config", "configs/gate_b1.yaml",
                    "--variant", variant,
                    "--train-split", "train",
                    "--val-split", "val",
                    "--out-json", str(ds_dir / f"benchmark_{variant}.json"),
                ],
                env=env,
                stage_timeout_s=600,
                deadline=deadline,
            )
            status["stages_completed"].append("benchmark")
        elif phase == "train":
            cmd = [
                sys.executable, "scripts/gate_b1.py", "train",
                "--config", "configs/gate_b1.yaml",
                "--variant", variant,
                "--clip-mode", clip_mode,
                "--train-split", "train",
                "--val-split", "val",
                "--seed", seed,
                "--max-epochs", max_epochs,
                "--run-dir", str(run_dir),
            ]
            if n_pairs and n_pairs.lower() != "all":
                cmd += ["--n-pairs", n_pairs]
            if drive_root is not None:
                cmd += ["--drive-sync-dir", str(drive_root / "runs_b1")]
            _run_guarded(cmd, env=env, stage_timeout_s=int(max_runtime_s), deadline=deadline)
            status["stages_completed"].append(f"train_{variant}")

            ckpt_best = run_dir / "ckpt_best"
            if ckpt_best.exists() and variant != "b1.1_code" and clip_mode == "full":
                for pmode in ("paraphrase", "semantic_transfer"):
                    ev_cmd = [
                        sys.executable, "scripts/gate_b1.py", "eval-val",
                        "--config", "configs/gate_b1.yaml",
                        "--split", "val",
                        "--variant", variant,
                        "--checkpoint", str(ckpt_best),
                        "--prompt-mode", pmode,
                        "--out-json", str(run_dir / f"eval_val_{pmode}.json"),
                    ]
                    if pmode == "semantic_transfer":
                        ev_cmd += ["--language-regression", "--kv-parity"]
                    _run_guarded(ev_cmd, env=env, stage_timeout_s=600, deadline=deadline)
                    status["stages_completed"].append(f"eval_{pmode}")
            if drive_root is not None:
                _sync_tree_safe(run_dir, drive_root / "runs_b1" / run_name, label=f"Local->Drive {run_name}")
        elif phase == "eval_semantic":
            ckpt_best = run_dir / "ckpt_best"
            if not ckpt_best.exists():
                raise FileNotFoundError(f"eval_semantic requires existing checkpoint at {ckpt_best}")
            for pmode in ("train", "paraphrase", "semantic_transfer"):
                ev_cmd = [
                    sys.executable, "scripts/gate_b1.py", "eval-val",
                    "--config", "configs/gate_b1.yaml",
                    "--split", "val",
                    "--variant", variant,
                    "--checkpoint", str(ckpt_best),
                    "--prompt-mode", pmode,
                    "--out-json", str(run_dir / f"eval_val_{pmode}.json"),
                ]
                if pmode == "semantic_transfer":
                    ev_cmd += ["--language-regression", "--kv-parity"]
                _run_guarded(ev_cmd, env=env, stage_timeout_s=600, deadline=deadline)
                status["stages_completed"].append(f"eval_{pmode}")
            if drive_root is not None:
                _sync_tree_safe(run_dir, drive_root / "runs_b1" / run_name, label=f"Local->Drive {run_name}")

        status["ok"] = True
    except Exception as exc:
        status["ok"] = False
        status["error"] = f"{type(exc).__name__}: {exc}"
        status["traceback"] = traceback.format_exc()[-2000:]
        raise
    finally:
        status["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
        tar_p = _pack_reports(repo_dir, run_dir, status)
        print(
            f"\n[remote-b1-w3] Packed {tar_p} ({tar_p.stat().st_size / 1024:.1f} KB, ok={status['ok']}, elapsed={status['elapsed_seconds']}s)",
            flush=True,
        )
        drive_synced = False
        if drive_root is not None and Path("/content/drive/MyDrive").exists():
            try:
                dst_run = drive_root / "runs_b1" / run_name
                dst_run.mkdir(parents=True, exist_ok=True)
                if run_dir.exists():
                    _sync_tree_safe(run_dir, dst_run, label=f"Final Drive sync {run_name}")
                tmp_tar = dst_run / ".b1_train_reports.tar.gz.tmp"
                dst_tar = dst_run / "b1_train_reports.tar.gz"
                shutil.copy2(tar_p, tmp_tar)
                tmp_tar.replace(dst_tar)
                if REMOTE_LOG_PATH.exists():
                    tmp_log = dst_run / ".b1_train_remote.log.tmp"
                    shutil.copy2(REMOTE_LOG_PATH, tmp_log)
                    tmp_log.replace(dst_run / "b1_train_remote.log")
                if hasattr(os, "sync"):
                    os.sync()
                drive_synced = dst_tar.exists() and dst_tar.stat().st_size == tar_p.stat().st_size
                print(f"[remote-b1-w3/drive] Final archive verified on Drive: {dst_tar} (ok={drive_synced})", flush=True)
            except OSError as exc:
                print(f"[remote-b1-w3/drive] WARN final Drive sync failed: {exc}", flush=True)
        _write_remote_status("DONE" if status["ok"] else "FAILED", run_name=run_name, extra=f"elapsed={status['elapsed_seconds']}s drive_synced={int(drive_synced)}")
        _maybe_auto_unassign(auto_unassign=auto_unassign, drive_synced=drive_synced)


if __name__ == "__main__":
    main()
