"""Launch `scripts/colab_remote_job.py` detached in the background on a Colab VM.

Executed via `colab exec -s <session> --env ... -f scripts/colab_detach_launcher.py`.
Once the detached worker is verified running (alive after a 2s startup check), this
launcher exits cleanly so the local macOS client can disconnect and close the lid.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

PID_PATH = Path("/content/embodied_remote.pid")
LOG_PATH = Path("/content/embodied_remote.log")
STATUS_PATH = Path("/content/embodied_remote.status")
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
                f"ERROR: Detached EmbodiedRL worker is already running (pid={old_pid}). "
                "Use `--status`, `--tail`, or `--fetch` on this session, or pass a new `--session <name>`."
            )

    REPO_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "-xzf", str(SRC_TAR), "-C", str(REPO_DIR)], check=True)

    run_name = os.environ.get("EMBODIED_RUN_NAME", "colab_3d_t3_curr")
    env = os.environ.copy()
    env["EMBODIED_SKIP_UNTAR"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    STATUS_PATH.write_text(f"STARTING run={run_name}\n", encoding="utf-8")

    with LOG_PATH.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            [sys.executable, "-u", str(REPO_DIR / "scripts" / "colab_remote_job.py")],
            cwd=str(REPO_DIR),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )

    PID_PATH.write_text(f"{proc.pid}\n", encoding="utf-8")
    time.sleep(2.0)

    rc = proc.poll()
    if rc is not None:
        tail = LOG_PATH.read_text(encoding="utf-8", errors="replace")[-2000:]
        STATUS_PATH.write_text(f"FAILED rc={rc} run={run_name}\n", encoding="utf-8")
        print(f"[detach] Worker exited immediately with rc={rc}:\n{tail}", flush=True)
        raise SystemExit(rc or 1)

    print(
        f"[detach] EmbodiedRL worker started in background: pid={proc.pid} run={run_name} log={LOG_PATH}",
        flush=True,
    )


if __name__ == "__main__":
    main()
