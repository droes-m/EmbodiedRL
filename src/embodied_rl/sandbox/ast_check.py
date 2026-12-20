"""Layer 1 static AST validation for untrusted controller code."""

from __future__ import annotations

import ast
import re


ALLOWED_IMPORTS = frozenset(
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

FORBIDDEN_CALLS = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "open",
        "input",
        "breakpoint",
    }
)

FORBIDDEN_ATTRS = frozenset(
    {
        "__builtins__",
        "__globals__",
        "__subclasses__",
        "__bases__",
        "__mro__",
        "__class__",
        "__code__",
        "__closure__",
        "__dict__",
        "__loader__",
        "__spec__",
        "__import__",
    }
)

_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?([^\n]*)\n(.*?)```", re.DOTALL | re.IGNORECASE)
_OPEN_FENCE_RE = re.compile(r"^[ \t]*```(?:python|py)?([^\n]*)\n", re.MULTILINE | re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def has_unclosed_code_fence(raw_text: str) -> bool:
    """Return True when the output opened a ```python fence but hit max_tokens before closing it."""
    cleaned = _THINK_BLOCK_RE.sub("", raw_text)
    if _CODE_BLOCK_RE.search(cleaned) is not None or _CODE_BLOCK_RE.search(raw_text) is not None:
        return False
    return _OPEN_FENCE_RE.search(cleaned) is not None


def parse_code_intent(raw_text: str) -> tuple[str, str]:
    """Extract the final Controller code block AND its intent ('probe' or 'submit').

    Intent is 'probe' when the selected fence header contains '# probe' (e.g.
    ```` ```python # probe ````) or its first non-empty line is `# probe`; otherwise 'submit'.
    """
    cleaned = _THINK_BLOCK_RE.sub("", raw_text)

    def _pick(text: str) -> tuple[str, str] | None:
        matches = [(m.group(1) or "", m.group(2).strip()) for m in _CODE_BLOCK_RE.finditer(text) if m.group(2).strip()]
        if not matches:
            return None
        ctrl = [pair for pair in matches if "class Controller" in pair[1]]
        header, body = ctrl[-1] if ctrl else matches[-1]
        first_line = next((ln.strip().lower() for ln in body.splitlines() if ln.strip()), "")
        is_probe = ("# probe" in header.lower()) or (first_line == "# probe") or first_line.startswith("# probe ")
        return body, ("probe" if is_probe else "submit")

    picked = _pick(cleaned)
    if picked is not None:
        return picked
    picked_all = _pick(raw_text)
    if picked_all is not None:
        return picked_all

    stripped = cleaned.strip()
    first_line = next((ln.strip().lower() for ln in stripped.splitlines() if ln.strip()), "")
    is_probe = (first_line == "# probe") or first_line.startswith("# probe ")
    return stripped, ("probe" if is_probe else "submit")


def extract_code(raw_text: str) -> str:
    """Extract the final Controller Python code block from free-form model output."""
    code, _ = parse_code_intent(raw_text)
    return code


def validate_controller_code(
    code: str, max_bytes: int = 32_768
) -> tuple[bool, str | None, str | None]:
    """Statically validate untrusted Python code before launching a sandboxed worker.

    Returns:
        (is_valid, error_type, error_message)
    """
    if not code or not code.strip():
        return False, "empty_code", "Controller code is empty."
    if len(code.encode("utf-8")) > max_bytes:
        return False, "code_too_large", f"Controller code exceeds {max_bytes} bytes."

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, "syntax_error", f"SyntaxError at line {exc.lineno}: {exc.msg}"

    has_controller_class = False
    has_act_method = False

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".")[0]
                if root_pkg not in ALLOWED_IMPORTS:
                    return False, "import_violation", f"Disallowed import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0 or not node.module:
                return False, "import_violation", "Relative imports are disallowed."
            root_pkg = node.module.split(".")[0]
            if root_pkg not in ALLOWED_IMPORTS:
                return False, "import_violation", f"Disallowed import: {node.module}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                return False, "security_violation", f"Disallowed builtin call: {node.func.id}"
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTRS:
                return False, "security_violation", f"Disallowed attribute access: {node.attr}"
        elif isinstance(node, ast.ClassDef) and node.name == "Controller":
            has_controller_class = True
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "act":
                    has_act_method = True

    if not has_controller_class:
        return False, "missing_interface", "No `class Controller` definition found."
    if not has_act_method:
        return False, "missing_interface", "`Controller` must define an `act(self, obs)` method."

    return True, None, None
