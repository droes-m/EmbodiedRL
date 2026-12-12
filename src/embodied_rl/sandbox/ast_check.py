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

_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def extract_code(raw_text: str) -> str:
    """Extract the final Controller Python code block from free-form model output.

    Preserves full flexibility for the model to reason before/after the code (including
    <think>...</think> blocks or multiple draft code blocks). Preference order:
      1. Last fenced block outside <think> that defines `class Controller`.
      2. Last fenced block outside <think> (any Python block).
      3. Last fenced block anywhere in raw_text (fallback if only inside <think>).
      4. Raw text stripped (if model emitted bare code without fences).
    """
    cleaned = _THINK_BLOCK_RE.sub("", raw_text)
    blocks = [m.group(1).strip() for m in _CODE_BLOCK_RE.finditer(cleaned) if m.group(1).strip()]

    controller_blocks = [b for b in blocks if "class Controller" in b]
    if controller_blocks:
        return controller_blocks[-1]
    if blocks:
        return blocks[-1]

    # Fallback: check full raw_text in case fences appeared before an unclosed </think>
    all_blocks = [m.group(1).strip() for m in _CODE_BLOCK_RE.finditer(raw_text) if m.group(1).strip()]
    all_ctrl = [b for b in all_blocks if "class Controller" in b]
    if all_ctrl:
        return all_ctrl[-1]
    if all_blocks:
        return all_blocks[-1]

    return cleaned.strip()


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
