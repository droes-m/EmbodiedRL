"""Self-contained remote job executed on a Google Colab GPU VM via `colab exec`.

Optimizations & safety:
  - Skips packages already preinstalled on Colab (`importlib.util.find_spec`) + uses `uv` if present.
  - Enables `HF_XET_HIGH_PERFORMANCE=1` for fast model weight download on GCP links.
  - Streams subprocess output live through Python `sys.stdout` (or to `/content/embodied_remote.log`
    when launched detached via `scripts/colab_detach_launcher.py`).
  - Atomically updates `/content/embodied_run_out.tar.gz` on every eval checkpoint so `Ctrl+C` or
    crash rescues all completed steps before `colab stop`.
  - Optional Google Drive checkpoint mirroring (`EMBODIED_DRIVE_DIR`) + safe self-unassign
    (`EMBODIED_AUTO_UNASSIGN=1`, ONLY triggered after verified Drive sync!).
"""

from __future__ import annotations

import datetime
import importlib.util
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

STATUS_PATH = Path("/content/embodied_remote.status")
REMOTE_LOG_PATH = Path("/content/embodied_remote.log")


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_status(state: str, *, run_name: str, extra: str = "", path: Path = STATUS_PATH) -> None:
    """Atomically write remote job status for `--status` / `--tail` polling."""
    line = f"{state} pid={os.getpid()} run={run_name} ts={_utc_now()}"
    if extra:
        line = f"{line} {extra}"
    tmp = path.with_suffix(".status.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(line + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        pass


def sync_artifacts_to_drive(
    out_tar: Path,
    drive_root: Path,
    run_name: str,
    log_path: Path | None = REMOTE_LOG_PATH,
) -> bool:
    """Atomically mirror checkpoint tarball + log to Google Drive. Returns True iff verified."""
    if not out_tar.exists() or out_tar.stat().st_size == 0:
        return False
    if not drive_root.parent.exists():
        print(f"[drive] Skipping Drive sync: mount parent {drive_root.parent} missing.", flush=True)
        return False
    try:
        target_dir = drive_root / run_name
        target_dir.mkdir(parents=True, exist_ok=True)
        dest_tar = target_dir / f"{run_name}.tar.gz"
        tmp_tar = target_dir / f".{run_name}.tar.gz.tmp"
        shutil.copy2(out_tar, tmp_tar)
        os.replace(tmp_tar, dest_tar)
        if log_path is not None and log_path.exists():
            dest_log = target_dir / f"{run_name}_remote.log"
            tmp_log = target_dir / f".{run_name}_remote.log.tmp"
            shutil.copy2(log_path, tmp_log)
            os.replace(tmp_log, dest_log)
        if hasattr(os, "sync"):
            os.sync()
        ok = dest_tar.exists() and dest_tar.stat().st_size == out_tar.stat().st_size
        if ok:
            mb = dest_tar.stat().st_size / (1024 * 1024)
            print(f"[drive] Synced {dest_tar} ({mb:.2f} MB)", flush=True)
        return ok
    except OSError as exc:
        print(f"[drive] Warning: Drive sync failed: {exc}", flush=True)
        return False


def maybe_auto_unassign(*, auto_unassign: bool, drive_synced: bool, delay_s: float = 5.0) -> bool:
    """Release the Colab VM from inside the runtime ONLY when safe (Drive backup verified)."""
    if not auto_unassign:
        return False
    if not drive_synced:
        print(
            "[CU Guard] Skipping auto-unassign because Google Drive backup was NOT verified. "
            "Run `./scripts/run_colab_cli.sh --fetch` to download artifacts and stop the VM.",
            flush=True,
        )
        return False
    print(f"[CU Guard] Drive backup verified. Waiting {delay_s:.0f}s to flush Drive before unassign...", flush=True)
    if delay_s > 0:
        time.sleep(delay_s)
    try:
        from google.colab import runtime  # type: ignore[import-not-found]

        print("[CU Guard] Calling google.colab.runtime.unassign() now (0 idle CUs).", flush=True)
        runtime.unassign()
        return True
    except Exception as exc:
        print(
            f"[CU Guard] Auto-unassign unavailable ({exc}); stop manually with `colab stop`.",
            flush=True,
        )
        return False


def _start_drive_watcher(
    out_tar: Path,
    drive_root: Path,
    run_name: str,
    stop_event: threading.Event,
    poll_s: float = 30.0,
) -> threading.Thread:
    """Background daemon that mirrors `out_tar` to Google Drive whenever a new checkpoint lands."""

    def _loop() -> None:
        last_mtime = 0.0
        while not stop_event.wait(poll_s):
            if out_tar.exists():
                mtime = out_tar.stat().st_mtime
                if mtime > last_mtime:
                    if sync_artifacts_to_drive(out_tar, drive_root, run_name):
                        last_mtime = mtime

    t = threading.Thread(target=_loop, name="drive-sync-watcher", daemon=True)
    t.start()
    return t


def _run(cmd: list[str], *, env: dict[str, str] | None = None, check: bool = True) -> int:
    print(f"[remote] $ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
    rc = proc.wait()
    if check and rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)
    return rc


def _pip_install_missing(pkgs: list[tuple[str, str]]) -> None:
    """Install only packages not already importable on the Colab VM."""
    missing = [pip_name for mod_name, pip_name in pkgs if importlib.util.find_spec(mod_name) is None]
    if not missing:
        print("[remote] All Python dependencies already installed.", flush=True)
        return
    uv_bin = shutil.which("uv")
    if uv_bin:
        _run([uv_bin, "pip", "install", "--system", "-q", *missing])
    else:
        _run([sys.executable, "-m", "pip", "install", "-q", *missing])


def main() -> None:
    repo = Path("/content/EmbodiedRL")
    repo.mkdir(parents=True, exist_ok=True)
    if os.environ.get("EMBODIED_SKIP_UNTAR", "0") != "1":
        _run(["tar", "-xzf", "/content/embodied_rl_src.tar.gz", "-C", str(repo)])
    os.chdir(repo)

    use_vllm = os.environ.get("EMBODIED_USE_VLLM", "0") == "1"
    vllm_quant = os.environ.get("EMBODIED_VLLM_QUANT", "auto")
    run_tests = os.environ.get("EMBODIED_RUN_TESTS", "1") == "1"
    dry_run = os.environ.get("EMBODIED_DRY_RUN", "1") == "1"
    model_id = os.environ.get("EMBODIED_MODEL", "Qwen/Qwen3-4B")
    run_name = os.environ.get("EMBODIED_RUN_NAME", "colab_3d_t3_curr")
    steps = os.environ.get("EMBODIED_STEPS", "60")
    group_size = os.environ.get("EMBODIED_GROUP_SIZE", "8")
    turns = os.environ.get("EMBODIED_TURNS", "3")
    reward_mode = os.environ.get("EMBODIED_REWARD_MODE", "shaped")
    resume_from = os.environ.get("EMBODIED_RESUME_FROM", "").strip()
    drive_dir_raw = os.environ.get("EMBODIED_DRIVE_DIR", "").strip()
    auto_unassign = os.environ.get("EMBODIED_AUTO_UNASSIGN", "0") == "1"

    write_status("RUNNING", run_name=run_name)

    print("\n=== GPU Hardware & Python ===", flush=True)
    print(f"Python: {sys.version}", flush=True)
    _run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        check=False,
    )

    print("\n=== Checking Python dependencies (fast cold-start) ===", flush=True)
    req_pkgs: list[tuple[str, str]] = [
        ("mujoco", "mujoco"),
        ("peft", "peft"),
        ("accelerate", "accelerate"),
        ("safetensors", "safetensors"),
        ("yaml", "pyyaml"),
        ("pytest", "pytest"),
    ]
    if use_vllm:
        req_pkgs.append(("vllm", "vllm"))
    _pip_install_missing(req_pkgs)
    if importlib.util.find_spec("embodied_rl") is None:
        _run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "."])

    env = os.environ.copy()
    env["MUJOCO_GL"] = "egl"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["HF_XET_HIGH_PERFORMANCE"] = "1"
    env["PYTHONPATH"] = f"{repo / 'src'}:{env.get('PYTHONPATH', '')}".rstrip(":")

    if run_tests:
        print("\n=== Verifying Linux seccomp-bpf + EGL 3D + Stage 2 Harness ===", flush=True)
        _run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-v",
                "tests/test_tier2_3d.py",
                "tests/test_harness_stage1.py",
                "tests/test_stage2_and_colab.py",
            ],
            env=env,
        )

    runs_root = Path("/content/embodied_runs")
    runs_root.mkdir(parents=True, exist_ok=True)
    out_tar = Path("/content/embodied_run_out.tar.gz")
    drive_root = Path(drive_dir_raw) if drive_dir_raw else None
    stop_watcher = threading.Event()
    watcher_thread: threading.Thread | None = None
    if drive_root is not None:
        watcher_thread = _start_drive_watcher(out_tar, drive_root, run_name, stop_watcher)

    train_cmd = [
        sys.executable,
        "scripts/train_rl.py",
        "--backend",
        "torch",
        "--runs-root",
        str(runs_root),
        "--checkpoint-archive",
        str(out_tar),
        "--live-sync-archive",
        "/content/embodied_live_sync.tar.gz",
        "--name",
        run_name,
        "--model",
        model_id,
        "--families",
        "arm3d_peg_in_hole",
        "arm3d_reach",
        "--turns",
        turns,
        "--curriculum",
        "--reward-mode",
        reward_mode,
        "--steps",
        steps,
        "--group-size",
        group_size,
        "--max-tokens",
        "2048",
        "--free-tokens",
        "800",
        "--kl-beta",
        "0.04",
        "--grad-clip",
        "0.3",
        "--eval-every",
        "10",
        "--val-tasks",
        "6",
        "--vllm-quant",
        vllm_quant,
    ]
    if use_vllm:
        train_cmd.append("--use-vllm")
    if dry_run:
        train_cmd.append("--dry-run")
    if resume_from:
        train_cmd.extend(["--resume-from", resume_from])

    print("\n=== Starting EmbodiedRL CUDA Run ===", flush=True)
    exit_code = 0
    drive_synced = False
    try:
        _run(train_cmd, env=env)
    except subprocess.CalledProcessError as exc:
        exit_code = exc.returncode or 1
        raise
    except BaseException:
        exit_code = 1
        raise
    finally:
        stop_watcher.set()
        if watcher_thread is not None:
            watcher_thread.join(timeout=5.0)
        # Always pack latest run directory so even partial/interrupted runs are rescuable
        run_dirs = sorted([p for p in runs_root.iterdir() if p.is_dir()])
        if run_dirs:
            latest = run_dirs[-1]
            tmp_tar = out_tar.with_suffix(".tar.gz.tmp")
            with tarfile.open(tmp_tar, "w:gz") as tf:
                tf.add(latest, arcname=latest.name)
            os.replace(tmp_tar, out_tar)
            size_mb = out_tar.stat().st_size / (1024 * 1024)
            print(f"\n[remote] Packed {latest.name} -> {out_tar} ({size_mb:.2f} MB)", flush=True)
            if drive_root is not None:
                drive_synced = sync_artifacts_to_drive(out_tar, drive_root, run_name)
        state = "DONE" if exit_code == 0 else "FAILED"
        write_status(
            state,
            run_name=run_name,
            extra=f"rc={exit_code} drive_synced={int(drive_synced)}",
        )
        maybe_auto_unassign(auto_unassign=auto_unassign, drive_synced=drive_synced)


if __name__ == "__main__":
    main()
