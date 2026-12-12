"""Isolated controller worker executed inside macOS sandbox-exec (or container).

Communicates with the trusted simulator/evaluator process strictly via line-delimited JSON
over stdin/stdout. Never imports MuJoCo or accesses simulation state directly.
"""

from __future__ import annotations

import builtins
import json
import resource
import sys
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


def main() -> None:
    # Pre-import numpy before tightening limits if needed (stays read-only inside sandbox)
    import numpy as _np

    _apply_resource_limits(cpu_seconds=4, memory_mb=512)

    controller = None
    # Register a real module in sys.modules so @dataclass, typing, and enum work seamlessly
    ctrl_module = types.ModuleType("__controller__")
    ctrl_module.__dict__["__builtins__"] = SAFE_BUILTINS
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
                if hasattr(controller, "reset"):
                    controller.reset(_to_numpy_vectors(msg.get("task_info", {}), _np))
                _send({"ok": True})

            elif cmd == "act":
                if controller is None:
                    _send({"ok": False, "error_type": "runtime_error", "error": "Controller not loaded"})
                    return
                action = controller.act(_to_numpy_vectors(msg["obs"], _np))
                if hasattr(action, "tolist"):
                    action = action.tolist()
                if not isinstance(action, (list, tuple)):
                    _send(
                        {
                            "ok": False,
                            "error_type": "invalid_action",
                            "error": f"Expected list/tuple action, got {type(action).__name__}",
                        }
                    )
                    return
                action_floats = [float(x) for x in action]
                _send({"ok": True, "action": action_floats})

            elif cmd == "quit":
                _send({"ok": True})
                return

            else:
                _send({"ok": False, "error_type": "protocol_error", "error": f"Unknown cmd: {cmd}"})
                return

        except MemoryError as exc:
            _send({"ok": False, "error_type": "memory_limit", "error": str(exc)})
            return
        except Exception as exc:  # noqa: BLE001
            _send({"ok": False, "error_type": "runtime_error", "error": f"{type(exc).__name__}: {exc}"})
            return


if __name__ == "__main__":
    main()
