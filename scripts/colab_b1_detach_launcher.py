"""Launch `scripts/colab_b1_train_job.py` detached in the background on a Colab L4 VM.

Executed via `colab exec -s <session> --env ... -f scripts/colab_b1_detach_launcher.py`.
Once verified alive after a 2.5s startup check, this launcher exits 0 so you can safely close
your laptop lid while training runs on Colab and mirrors checkpoints + reports to Google Drive.
"""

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
    if drive_dir and not Path("/content/drive/MyDrive").exists():
        raise SystemExit(
            f"ERROR: B1_DRIVE_CACHE_DIR='{drive_dir}' requested, but /content/drive/MyDrive is not mounted!"
        )

    REPO_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "-xzf", str(SRC_TAR), "-C", str(REPO_DIR)], check=True)

    run_name = os.environ.get("B1_RUN_NAME", "b1_w3")
    env = os.environ.copy()
    env["B1_SKIP_UNTAR"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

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


if __name__ == "__main__":
    main()
