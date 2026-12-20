"""Launch `scripts/colab_b1_train_job.py` detached in the background on a Colab L4 VM.

Executed via `colab exec -s <session> --env ... -f scripts/colab_b1_detach_launcher.py`.
Once verified alive after a 2.5s startup check, this launcher exits 0 so you can safely close
your laptop lid while training runs on Colab and mirrors checkpoints + reports to Google Drive.
"""

import json
import os
from pathlib import Path
import subprocess
import sys
import time

PID_PATH = Path("/content/b1_train_remote.pid")
LOG_PATH = Path("/content/b1_train_remote.log")
STATUS_PATH = Path("/content/b1_train_remote.status")
SRC_TAR = Path("/content/embodied_rl_src.tar.gz")
REPO_DIR = Path("/content/EmbodiedRL")


def _pid_is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def main() -> None:
    if PID_PATH.exists():
        try:
            old_pid = int(PID_PATH.read_text(encoding="utf-8").strip())
        except ValueError:
            old_pid = -1
        if old_pid > 0 and _pid_is_alive(old_pid):
            raise SystemExit(
                f"ERROR: Detached Gate B1 worker is already running (pid={old_pid}). "
                "Use `--status`, `--tail`, or `--fetch`, or pass a different `--session <name>`."
            )

    drive_dir = os.environ.get("B1_DRIVE_CACHE_DIR", "").strip()
    rclone_remote = os.environ.get("B1_RCLONE_REMOTE", "").strip()
    rclone_conf = os.environ.get("B1_RCLONE_CONF", "").strip()
    drive_guard_sha = os.environ.get("B1_DRIVE_GUARD_SHA256", "").strip()
    if rclone_remote:
        if not rclone_conf or not Path(rclone_conf).exists():
            raise SystemExit(
                f"ERROR: B1_RCLONE_REMOTE='{rclone_remote}' requested, but rclone config '{rclone_conf}' is missing!"
            )
    elif drive_dir and not Path("/content/drive/MyDrive").exists():
        raise SystemExit(
            f"ERROR: B1_DRIVE_CACHE_DIR='{drive_dir}' requested, but /content/drive/MyDrive is not mounted!"
        )
    if not rclone_remote and drive_dir and drive_guard_sha:
        guard_p = Path(drive_dir) / ".drive_owner_guard.json"
        if not guard_p.exists():
            raise SystemExit(
                f"ERROR: WRONG GOOGLE DRIVE ACCOUNT! Missing {guard_p}. Refusing to start worker."
            )
        actual_sha = str(json.loads(guard_p.read_text(encoding="utf-8")).get("owner_sha256", "")).strip().lower()
        if actual_sha != drive_guard_sha.lower():
            raise SystemExit(
                f"ERROR: WRONG GOOGLE DRIVE ACCOUNT! Guard mismatch in {guard_p}. Refusing to start worker."
            )
        print(f"[Account Guard] Verified Google Drive owner marker: {guard_p}", flush=True)

    print("[detach-b1] Unpacking repo & starting detached worker...", flush=True)
    REPO_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "-xzf", str(SRC_TAR), "-C", str(REPO_DIR)], check=True)

    run_name = os.environ.get("B1_RUN_NAME", "b1_w3")
    auto_unassign = os.environ.get("B1_AUTO_UNASSIGN", "0").strip() == "1"
    hold_kernel = os.environ.get("B1_DETACH_HOLD_KERNEL", "1").strip() == "1"

    env = os.environ.copy()
    env["B1_SKIP_UNTAR"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    if hold_kernel:
        # Let this IPython kernel cell handle runtime.unassign() natively once proc finishes!
        env["B1_AUTO_UNASSIGN"] = "0"

    STATUS_PATH.write_text(f"STARTING run={run_name}\n", encoding="utf-8")

    with LOG_PATH.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            [sys.executable, "-u", str(REPO_DIR / "scripts" / "colab_b1_train_job.py")],
            cwd=str(REPO_DIR),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )

    PID_PATH.write_text(f"{proc.pid}\n", encoding="utf-8")
    time.sleep(2.5)

    rc = proc.poll()
    if rc is not None:
        tail = LOG_PATH.read_text(encoding="utf-8", errors="replace")[-2000:]
        STATUS_PATH.write_text(f"FAILED rc={rc} run={run_name}\n", encoding="utf-8")
        print(f"[detach-b1] Worker exited immediately with rc={rc}:\n{tail}", flush=True)
        raise SystemExit(rc or 1)

    print(
        f"[detach-b1] Gate B1 worker running in background: pid={proc.pid} run={run_name} log={LOG_PATH}",
        flush=True,
    )

    if not hold_kernel:
        return

    # Stay silent on stdout so `colab exec --timeout 15` disconnects the laptop cleanly, while keeping
    # the remote Jupyter kernel BUSY so Colab Pro Background Execution does NOT idle-reclaim the VM!
    rc = proc.wait()
    status_txt = STATUS_PATH.read_text(encoding="utf-8", errors="replace").strip() if STATUS_PATH.exists() else ""
    drive_synced = "drive_synced=1" in status_txt
    unassigned = False
    if auto_unassign and drive_synced:
        time.sleep(8.0)
        try:
            from google.colab import runtime  # type: ignore[import-not-found]

            with LOG_PATH.open("a", encoding="utf-8") as log_fh:
                log_fh.write(f"\n[detach-b1/CU Guard] Kernel calling runtime.unassign() (rc={rc}, drive_synced=1).\n")
            runtime.unassign()
            unassigned = True
        except Exception as exc:
            with LOG_PATH.open("a", encoding="utf-8") as log_fh:
                log_fh.write(f"\n[detach-b1/CU Guard] Kernel runtime.unassign() unavailable: {exc}\n")
    else:
        with LOG_PATH.open("a", encoding="utf-8") as log_fh:
            log_fh.write(
                f"\n[detach-b1/CU Guard] Worker exited rc={rc} (auto_unassign={int(auto_unassign)}, drive_synced={int(drive_synced)}, unassigned={int(unassigned)}).\n"
            )


if __name__ == "__main__":
    main()
