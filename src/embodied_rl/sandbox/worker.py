"""Isolated controller worker executed inside macOS sandbox-exec (or container).

Communicates with the trusted simulator/evaluator process strictly via line-delimited JSON
over stdin/stdout. Never imports MuJoCo or accesses simulation state directly.
"""

from __future__ import annotations

import builtins
import json
import re
import resource
import sys
import traceback
import types


ALLOWED_IMPORT_ROOTS = frozenset(
    {
        "abc",
        "array",
        "bisect",
        "collections",
        "copy",
        "dataclasses",
        "decimal",
        "enum",
        "fractions",
        "functools",
        "heapq",
        "itertools",
        "math",
        "numbers",
        "numpy",
        "random",
        "statistics",
        "typing",
    }
)

SAFE_BUILTINS = {
    name: getattr(builtins, name)
    for name in (
        "abs",
        "all",
        "any",
        "bin",
        "bool",
        "bytearray",
        "bytes",
        "callable",
        "chr",
        "classmethod",
        "complex",
        "dict",
        "divmod",
        "enumerate",
        "filter",
        "float",
        "format",
        "frozenset",
        "hasattr",
        "hash",
        "hex",
        "id",
        "int",
        "isinstance",
        "issubclass",
        "iter",
        "len",
        "list",
        "map",
        "max",
        "min",
        "next",
        "object",
        "oct",
        "ord",
        "pow",
        "property",
        "range",
        "repr",
        "reversed",
        "round",
        "set",
        "slice",
        "sorted",
        "staticmethod",
        "str",
        "sum",
        "super",
        "tuple",
        "type",
        "zip",
        "Exception",
        "AssertionError",
        "AttributeError",
        "IndexError",
        "KeyError",
        "NotImplementedError",
        "RuntimeError",
        "StopIteration",
        "TypeError",
        "ValueError",
        "ZeroDivisionError",
        "__build_class__",
    )
}

# Silent no-op print so debug prints in generated code never corrupt the JSON stdout pipe
SAFE_BUILTINS["print"] = lambda *args, **kwargs: None


def _safe_import(name: str, globals=None, locals=None, fromlist=(), level=0):
    if level != 0:
        raise ImportError("Relative imports are not allowed")
    root = name.split(".")[0]
    if root not in ALLOWED_IMPORT_ROOTS:
        raise ImportError(f"Import of '{name}' is not allowed")
    return builtins.__import__(name, globals, locals, fromlist, level)


SAFE_BUILTINS["__import__"] = _safe_import


def _apply_resource_limits(cpu_seconds: int = 4, memory_mb: int = 512) -> None:
    """Apply POSIX resource limits inside the isolated worker."""
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
    except (ValueError, OSError):
        pass
    # Prevent creating files
    try:
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    except (ValueError, OSError):
        pass
    # Cap virtual/data memory if supported by OS without breaking NumPy pre-allocations
    try:
        mem_bytes = memory_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_DATA, (mem_bytes, mem_bytes))
    except (ValueError, OSError):
        pass


def _send(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def _to_numpy_vectors(mapping: dict, np_mod) -> dict:
    """Convert numeric list values to float64 np.ndarray so vector math works naturally."""
    out = {}
    for k, v in mapping.items():
        if isinstance(v, list) and v and all(isinstance(x, (int, float)) for x in v):
            out[k] = np_mod.asarray(v, dtype=np_mod.float64)
        else:
            out[k] = v
    return out


_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]+")
_INJECT_TOKENS = ("<|", "|>", "<think>", "</think>", "```")
_MAX_PRINT_LINES = 6
_MAX_PRINT_LINE_CHARS = 80
_MAX_PRINT_TOTAL_CHARS = 320


class _BoundedPrintBuffer:
    """Bounded, sanitized debug print buffer active strictly during probe rollouts.

    Keeps the first 2 lines, up to 2 evenly sampled middle lines, and the last 2 lines
    (at most 6 lines / 320 chars total) so per-step print() loops never blow context.
    """

    def __init__(self) -> None:
        self._head: list[str] = []
        self._rest: list[str] = []
        self._total_seen: int = 0

    def clear(self) -> None:
        self._head.clear()
        self._rest.clear()
        self._total_seen = 0

    @staticmethod
    def _sanitize(text: str) -> str:
        clean = _CONTROL_RE.sub(" ", text).strip()
        for tok in _INJECT_TOKENS:
            clean = clean.replace(tok, "")
        clean = clean.encode("ascii", errors="ignore").decode("ascii").strip()
        if len(clean) > _MAX_PRINT_LINE_CHARS:
            clean = clean[: _MAX_PRINT_LINE_CHARS - 3] + "..."
        return clean

    def __call__(self, *args, **kwargs) -> None:
        sep = kwargs.get("sep", " ")
        if not isinstance(sep, str):
            sep = " "
        raw = sep.join(str(a) for a in args)
        line = self._sanitize(raw)
        if not line:
            return
        self._total_seen += 1
        if len(self._head) < 2:
            self._head.append(line)
        else:
            # Cap internal list at 256 recent entries to keep memory O(1)
            if len(self._rest) >= 256:
                self._rest = self._rest[::2]
            self._rest.append(line)

    def snapshot(self) -> list[str]:
        if not self._head and not self._rest:
            return []
        if len(self._rest) <= 4:
            selected = list(self._head) + list(self._rest)
        else:
            mid_idx1 = len(self._rest) // 3
            mid_idx2 = (2 * len(self._rest)) // 3
            selected = [
                *self._head,
                self._rest[mid_idx1],
                self._rest[mid_idx2],
                self._rest[-2],
                self._rest[-1],
            ]
        out: list[str] = []
        used = 0
        for item in selected[:_MAX_PRINT_LINES]:
            if used + len(item) > _MAX_PRINT_TOTAL_CHARS:
                rem = _MAX_PRINT_TOTAL_CHARS - used
                if rem >= 12:
                    out.append(item[: rem - 3] + "...")
                break
            out.append(item)
            used += len(item) + 1
        return out


_HOST_PATH_RE = re.compile(r"\s*\(/[^)]+\)")


def _format_debug_dict(dbg: object) -> str | None:
    """Sanitize optional controller `self.debug` dict (<=6 keys, <=80 chars total)."""
    if not isinstance(dbg, dict) or not dbg:
        return None
    parts: list[str] = []
    for idx, (k, v) in enumerate(dbg.items()):
        if idx >= 6:
            break
        ks = _BoundedPrintBuffer._sanitize(str(k))[:12]
        if not ks:
            continue
        if isinstance(v, bool):
            vs = "1" if v else "0"
        elif isinstance(v, int):
            vs = str(v)
        elif isinstance(v, float):
            vs = f"{v:.3f}"
        else:
            vs = _BoundedPrintBuffer._sanitize(str(v))[:16]
        parts.append(f"{ks}={vs}")
    if not parts:
        return None
    out = "{" + ", ".join(parts) + "}"
    return out[:80]


def _format_controller_error(exc: Exception, source_lines: list[str], step_idx: int | None) -> str:
    """Format a concise runtime error strictly referencing <controller> frames (zero host paths)."""
    tb_frames = traceback.extract_tb(exc.__traceback__)
    ctrl_frame = None
    for frame in reversed(tb_frames):
        if frame.filename == "<controller>":
            ctrl_frame = frame
            break

    exc_text = _HOST_PATH_RE.sub("", str(exc))
    base = f"{type(exc).__name__}: {exc_text}"
    if ctrl_frame is None:
        return base[:240]

    lineno = ctrl_frame.lineno or 0
    func = ctrl_frame.name or "<module>"
    step_tag = f" [step={step_idx}]" if step_idx is not None else ""
    code_snip = ""
    if 1 <= lineno <= len(source_lines):
        src = source_lines[lineno - 1].strip()
        if src:
            code_snip = f" | code: {src[:90]}"
    msg = f"{type(exc).__name__} at line {lineno} in {func}(){step_tag}: {exc_text}{code_snip}"
    return msg[:260]


def main() -> None:
    # Pre-import numpy before tightening limits if needed (stays read-only inside sandbox)
    import os as _os

    import numpy as _np

    _apply_resource_limits(cpu_seconds=4, memory_mb=512)
    if sys.platform.startswith("linux") and _os.environ.get("EMBODIED_RL_LINUX_SECCOMP") == "1":
        # Pre-import all allowed stdlib/numpy modules + NumPy 2.x lazy submodules into sys.modules
        # BEFORE locking openat() via seccomp-bpf, otherwise `np.random.uniform(...)` hits PermissionError!
        import importlib as _imp
        import importlib.util as _ilu

        _preload = list(sorted(ALLOWED_IMPORT_ROOTS)) + [
            "collections.abc",
            "numpy.fft",
            "numpy.linalg",
            "numpy.ma",
            "numpy.polynomial",
            "numpy.random",
        ]
        for _mod_name in _preload:
            try:
                _imp.import_module(_mod_name)
            except Exception:
                pass
        # Trigger any lazy C-extension/RNG initialization before openat() is blocked
        try:
            _ = float(_np.random.uniform(0.0, 1.0))
            _ = float(_np.random.default_rng(0).random())
            _ = float(_np.linalg.norm(_np.zeros(3)))
        except Exception:
            pass
        _sec_path = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "linux_seccomp.py")
        if _os.path.exists(_sec_path):
            _spec = _ilu.spec_from_file_location("_linux_seccomp", _sec_path)
            if _spec and _spec.loader:
                _mod = _ilu.module_from_spec(_spec)
                _spec.loader.exec_module(_mod)
                _mod.install_linux_seccomp_filter()

    controller = None
    source_lines: list[str] = []
    print_buf = _BoundedPrintBuffer()
    capture_prints = False
    last_step_idx: int | None = None

    # Register a real module in sys.modules so @dataclass, typing, and enum work seamlessly
    ctrl_module = types.ModuleType("__controller__")
    builtins_copy = dict(SAFE_BUILTINS)
    ctrl_module.__dict__["__builtins__"] = builtins_copy
    sys.modules["__controller__"] = ctrl_module
    namespace: dict = ctrl_module.__dict__

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
            cmd = msg.get("cmd")

            if cmd == "load":
                code = msg["code"]
                source_lines = code.splitlines()
                capture_prints = bool(msg.get("capture_prints", False))
                print_buf.clear()
                builtins_copy["print"] = print_buf if capture_prints else (lambda *a, **kw: None)
                last_step_idx = None
                exec(compile(code, "<controller>", "exec"), namespace, namespace)  # noqa: S102
                cls = namespace.get("Controller")
                if cls is None:
                    _send({"ok": False, "error_type": "missing_interface", "error": "No Controller class"})
                    return
                controller = cls()
                _send({"ok": True})

            elif cmd == "reset":
                if controller is None:
                    _send({"ok": False, "error_type": "runtime_error", "error": "Controller not loaded"})
                    return
                print_buf.clear()
                last_step_idx = None
                if hasattr(controller, "reset"):
                    controller.reset(_to_numpy_vectors(msg.get("task_info", {}), _np))
                _send({"ok": True})

            elif cmd == "act":
                if controller is None:
                    _send({"ok": False, "error_type": "runtime_error", "error": "Controller not loaded"})
                    return
                obs_raw = msg["obs"]
                last_step_idx = obs_raw.get("step") if isinstance(obs_raw, dict) else None
                action = controller.act(_to_numpy_vectors(obs_raw, _np))
                if hasattr(action, "tolist"):
                    action = action.tolist()
                if not isinstance(action, (list, tuple)):
                    _send(
                        {
                            "ok": False,
                            "error_type": "invalid_action",
                            "error": f"Expected list/tuple action, got {type(action).__name__}",
                            "prints": print_buf.snapshot() if capture_prints else [],
                        }
                    )
                    return
                action_floats = [float(x) for x in action]
                payload: dict = {"ok": True, "action": action_floats}
                if capture_prints:
                    dbg_str = _format_debug_dict(getattr(controller, "debug", None))
                    if dbg_str is not None:
                        payload["debug"] = dbg_str
                _send(payload)

            elif cmd == "get_prints":
                _send({"ok": True, "prints": print_buf.snapshot() if capture_prints else []})

            elif cmd == "quit":
                _send({"ok": True})
                return

            else:
                _send({"ok": False, "error_type": "protocol_error", "error": f"Unknown cmd: {cmd}"})
                return

        except MemoryError as exc:
            _send(
                {
                    "ok": False,
                    "error_type": "memory_limit",
                    "error": str(exc),
                    "prints": print_buf.snapshot() if capture_prints else [],
                }
            )
            return
        except Exception as exc:  # noqa: BLE001
            _send(
                {
                    "ok": False,
                    "error_type": "runtime_error",
                    "error": _format_controller_error(exc, source_lines, last_step_idx),
                    "prints": print_buf.snapshot() if capture_prints else [],
                }
            )
            return


if __name__ == "__main__":
    main()
