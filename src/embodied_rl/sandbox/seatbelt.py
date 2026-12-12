"""macOS Seatbelt (sandbox-exec) split-process execution wrapper for untrusted controllers."""

from __future__ import annotations

import json
import math
import os
import select
import subprocess
import sys
import tempfile
import time
from pathlib import Path


WORKER_SCRIPT = Path(__file__).resolve().parent / "worker.py"
SANDBOX_EXEC = "/usr/bin/sandbox-exec"


def _build_seatbelt_profile() -> str:
    """Build a strict deny-default macOS Seatbelt policy for the Python worker.

    - Denies all network access.
    - Denies all filesystem writes.
    - Denies process forking / spawning child processes.
    - Permits read-only access strictly to Python runtime, stdlib, venv site-packages,
      macOS dyld/system libraries, and worker.py (no access to user home, ~/.ssh, or repo).
    """
    python_exec = os.path.realpath(sys.executable)
    venv_prefix = os.path.realpath(sys.prefix)
    base_prefix = os.path.realpath(sys.base_prefix)
    worker_path = str(WORKER_SCRIPT)

    # Also allow parent directory of sys.executable (for uv-managed CPython installs)
    python_root = str(Path(python_exec).parent.parent)

    allowed_read_subpaths = sorted(
        {
            "/System/Library",
            "/usr/lib",
            "/usr/share",
            "/Library/Frameworks",
            "/opt/homebrew",
            "/private/var/db/dyld",
            venv_prefix,
            base_prefix,
            python_root,
        }
    )

    subpath_rules = "\n".join(f'  (subpath "{p}")' for p in allowed_read_subpaths)

    return f"""(version 1)
(deny default)

;; Explicitly deny network, writes, and child process creation
(deny network*)
(deny file-write*)
(deny process-fork)

;; Allow executing only this Python interpreter and mapping its shared libraries
(allow process-exec (literal "{python_exec}"))
(allow process-exec (literal "{sys.executable}"))
(allow sysctl-read)
(allow mach-lookup)
(allow ipc-posix-shm-read-data)

;; Allow stat()/realpath traversal on directories (does NOT allow reading file contents)
(allow file-read-metadata)

;; Allow reading & mapping libraries/files strictly inside Python/system/venv paths + worker.py
(allow file-read* file-map-executable
  (literal "/dev/null")
  (literal "/dev/urandom")
  (literal "/dev/random")
  (literal "/dev/dtracehelper")
  (literal "/")
  (literal "{worker_path}")
  (literal "{sys.executable}")
  (literal "{python_exec}")
{subpath_rules}
)
"""


class SandboxError(RuntimeError):
    """Structured error raised when an untrusted controller fails or violates constraints."""

    def __init__(self, error_type: str, message: str) -> None:
        super().__init__(f"[{error_type}] {message}")
        self.error_type = error_type
        self.message = message


class SandboxedControllerClient:
    """Runs an untrusted Controller inside a macOS sandbox-exec process over stdin/stdout IPC."""

    def __init__(
        self,
        code: str,
        action_dim: int,
        step_timeout_s: float = 0.25,
        load_timeout_s: float = 2.0,
        episode_timeout_s: float = 3.0,
        use_seatbelt: bool = True,
        capture_prints: bool = False,
    ) -> None:
        self.code = code
        self.action_dim = action_dim
        self.step_timeout_s = step_timeout_s
        self.load_timeout_s = load_timeout_s
        self.episode_timeout_s = episode_timeout_s
        self.use_seatbelt = use_seatbelt and sys.platform == "darwin" and os.path.exists(SANDBOX_EXEC)
        self.capture_prints = capture_prints
        self._proc: subprocess.Popen[str] | None = None
        self._profile_file: Path | None = None
        self._episode_start: float = 0.0
        self.last_error_prints: tuple[str, ...] = ()
        self.last_debug: str | None = None

    def __enter__(self) -> SandboxedControllerClient:
        env = {
            "PATH": "/usr/bin:/bin",
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
        }
        cmd = [sys.executable, "-I", "-u", str(WORKER_SCRIPT)]
        popen_extra: dict = {}
        if self.use_seatbelt:
            profile_text = _build_seatbelt_profile()
            fd, path_str = tempfile.mkstemp(prefix="embodied_rl_", suffix=".sb")
            with os.fdopen(fd, "w") as f:
                f.write(profile_text)
            self._profile_file = Path(path_str)
            cmd = [SANDBOX_EXEC, "-f", path_str, *cmd]
        elif sys.platform.startswith("linux"):
            env["EMBODIED_RL_LINUX_SECCOMP"] = "1"
            # Thread-safe C-level privilege drop (avoids unsafe preexec_fn inside multithreaded CUDA)
            if hasattr(os, "geteuid") and os.geteuid() == 0:
                popen_extra["user"] = 65534
                popen_extra["group"] = 65534

        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            cwd="/tmp",
            bufsize=1,
            **popen_extra,
        )
        resp = self._rpc(
            {"cmd": "load", "code": self.code, "capture_prints": self.capture_prints},
            timeout=self.load_timeout_s,
        )
        if not resp.get("ok"):
            self.last_error_prints = tuple(resp.get("prints") or ())
            raise SandboxError(resp.get("error_type", "load_error"), resp.get("error", "Unknown error"))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.poll() is None and self._proc.stdin is not None:
                    self._proc.stdin.write('{"cmd":"quit"}\n')
                    self._proc.stdin.flush()
                    self._proc.wait(timeout=0.2)
            except Exception:
                pass
            if self._proc.poll() is None:
                self._proc.kill()
                try:
                    self._proc.wait(timeout=0.5)
                except Exception:
                    pass
            self._proc = None
        if self._profile_file is not None:
            try:
                self._profile_file.unlink(missing_ok=True)
            except OSError:
                pass
            self._profile_file = None

    def _rpc(self, payload: dict, timeout: float) -> dict:
        if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
            raise SandboxError("worker_closed", "Sandbox worker is not running.")
        try:
            self._proc.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
            self._proc.stdin.flush()
        except BrokenPipeError as exc:
            stderr = self._read_stderr()
            raise SandboxError("worker_crashed", stderr or str(exc)) from exc

        ready, _, _ = select.select([self._proc.stdout], [], [], timeout)
        if not ready:
            self._proc.kill()
            raise SandboxError("timeout", f"Controller exceeded timeout of {timeout:.2f}s.")

        line = self._proc.stdout.readline()
        if not line:
            stderr = self._read_stderr()
            ret = self._proc.poll()
            raise SandboxError("worker_crashed", f"Worker exited (code={ret}): {stderr}".strip())

        try:
            return json.loads(line)
        except json.JSONDecodeError as exc:
            raise SandboxError("protocol_error", f"Malformed worker JSON: {line[:120]}") from exc

    def _read_stderr(self) -> str:
        if self._proc is None or self._proc.stderr is None:
            return ""
        try:
            ready, _, _ = select.select([self._proc.stderr], [], [], 0.05)
            if ready:
                return self._proc.stderr.read(512).strip()
        except Exception:
            pass
        return ""

    def reset(self, task_info: dict) -> None:
        self._episode_start = time.monotonic()
        self.last_error_prints = ()
        resp = self._rpc({"cmd": "reset", "task_info": task_info}, timeout=self.step_timeout_s)
        if not resp.get("ok"):
            self.last_error_prints = tuple(resp.get("prints") or ())
            raise SandboxError(resp.get("error_type", "reset_error"), resp.get("error", "Reset failed"))

    def get_prints(self) -> tuple[str, ...]:
        if not self.capture_prints or self._proc is None or self._proc.poll() is not None:
            return ()
        try:
            resp = self._rpc({"cmd": "get_prints"}, timeout=self.step_timeout_s)
            return tuple(resp.get("prints") or ())
        except SandboxError:
            return ()

    def act(self, obs: dict) -> list[float]:
        elapsed = time.monotonic() - self._episode_start
        remaining = self.episode_timeout_s - elapsed
        if remaining <= 0:
            if self._proc is not None:
                self._proc.kill()
            raise SandboxError("timeout", f"Episode exceeded {self.episode_timeout_s:.2f}s wall timeout.")

        resp = self._rpc({"cmd": "act", "obs": obs}, timeout=min(self.step_timeout_s, remaining))
        if not resp.get("ok"):
            self.last_error_prints = tuple(resp.get("prints") or ())
            raise SandboxError(resp.get("error_type", "runtime_error"), resp.get("error", "act() failed"))

        self.last_debug = resp.get("debug") if isinstance(resp.get("debug"), str) else None

        action = resp.get("action")
        if not isinstance(action, list) or len(action) != self.action_dim:
            raise SandboxError(
                "invalid_action",
                f"Expected action of length {self.action_dim}, got {action!r}",
            )
        for v in action:
            if not isinstance(v, (int, float)) or not math.isfinite(v):
                raise SandboxError("invalid_action", f"Non-finite action value: {action!r}")
        return [float(v) for v in action]
