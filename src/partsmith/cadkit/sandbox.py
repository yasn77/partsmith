"""AST guardrails, PARAMS extraction/patching, and isolated subprocess execution."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from partsmith.cadkit.types import CadKitError

ALLOWED_IMPORT_ROOTS: frozenset[str] = frozenset({"cadkit", "partsmith", "math", "numpy"})

FORBIDDEN_CALLS: frozenset[str] = frozenset(
    {
        "__import__",
        "eval",
        "exec",
        "compile",
        "open",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "input",
        "breakpoint",
        "memoryview",
        "type",
    }
)


@dataclass
class AstValidationResult:
    """Result of static AST safety validation for a model.py script."""

    valid: bool
    errors: list[str] = field(default_factory=list)
    has_params: bool = False


def _is_allowed_module(mod_name: str | None) -> bool:
    if not mod_name:
        return False
    if mod_name in ALLOWED_IMPORT_ROOTS:
        return True
    if mod_name.startswith("cadkit.") or mod_name.startswith("partsmith.cadkit"):
        return True
    return False


def _find_params_node(tree: ast.Module) -> tuple[ast.stmt, ast.expr] | None:
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name) and target.id == "PARAMS":
                    return stmt, stmt.value
        elif isinstance(stmt, ast.AnnAssign):
            if isinstance(stmt.target, ast.Name) and stmt.target.id == "PARAMS" and stmt.value:
                return stmt, stmt.value
    return None


def validate_script_ast(source: str, *, require_params: bool = False) -> AstValidationResult:
    """Validate script imports, forbidden calls/dunders, and optional top-level PARAMS dict."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return AstValidationResult(
            valid=False,
            errors=[f"SyntaxError at line {exc.lineno}: {exc.msg}"],
        )

    errors: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if not _is_allowed_module(alias.name):
                    errors.append(
                        f"Line {node.lineno}: import '{alias.name}' is not in allowlist "
                        f"{sorted(ALLOWED_IMPORT_ROOTS)}."
                    )
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0 or not _is_allowed_module(node.module):
                errors.append(f"Line {node.lineno}: import from '{node.module}' is not allowed.")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                errors.append(f"Line {node.lineno}: call to '{node.func.id}()' is forbidden.")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr.endswith("__"):
                errors.append(
                    f"Line {node.lineno}: access to dunder attribute '{node.attr}' is forbidden."
                )
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_CALLS or node.id in {"__builtins__", "__loader__", "__spec__"}:
                errors.append(f"Line {node.lineno}: reference to '{node.id}' is forbidden.")

    params_node = _find_params_node(tree)
    has_params = False
    if params_node is not None:
        _, val_node = params_node
        try:
            evaluated = ast.literal_eval(val_node)
            if not isinstance(evaluated, dict):
                errors.append("Top-level PARAMS must be a dict literal.")
            else:
                has_params = True
        except Exception:
            errors.append("Top-level PARAMS must contain only literal Python values.")
    elif require_params:
        errors.append("Missing required top-level `PARAMS = {...}` dictionary literal.")

    return AstValidationResult(valid=not errors, errors=errors, has_params=has_params)


def extract_params(source: str) -> dict[str, Any]:
    """Safely extract top-level PARAMS literal dictionary from model.py source."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise CadKitError(f"Cannot parse script to extract PARAMS: {exc}") from exc

    found = _find_params_node(tree)
    if found is None:
        return {}
    _, val_node = found
    try:
        val = ast.literal_eval(val_node)
    except Exception as exc:
        raise CadKitError(f"PARAMS must be a literal dict: {exc}") from exc
    if not isinstance(val, dict):
        raise CadKitError("Top-level PARAMS must be a dict.")
    return val


def patch_params_ast(
    source: str,
    updates: dict[str, Any],
    *,
    allow_new: bool = False,
) -> str:
    """Safely update key values inside top-level PARAMS = {...} without touching logic."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise CadKitError(f"Cannot parse script to patch PARAMS: {exc}") from exc

    found = _find_params_node(tree)
    if found is None:
        raise CadKitError("Cannot patch PARAMS: no top-level PARAMS dict found.")
    stmt, val_node = found
    if not isinstance(val_node, ast.Dict):
        raise CadKitError("Top-level PARAMS must be a dict literal.")

    current = extract_params(source)
    if not allow_new:
        unknown = [k for k in updates if k not in current]
        if unknown:
            raise CadKitError(
                f"Unknown PARAMS key(s): {unknown}. Available keys: {list(current.keys())}."
            )

    new_params = dict(current)
    new_params.update(updates)
    formatted_items = ",\n    ".join(f"{k!r}: {v!r}" for k, v in new_params.items())
    replacement = f"PARAMS = {{\n    {formatted_items},\n}}" if new_params else "PARAMS = {}"

    lines = source.splitlines(keepends=True)
    start_line = (stmt.lineno or 1) - 1
    end_line = (stmt.end_lineno or stmt.lineno or 1) - 1
    new_lines = lines[:start_line] + [replacement + "\n"] + lines[end_line + 1 :]
    patched = "".join(new_lines)

    # Confirm patched source remains valid
    extract_params(patched)
    return patched


@dataclass
class ExecutionResult:
    """Structured result returned by executing model.py in the sandboxed worker."""

    ok: bool
    assembly_name: str = ""
    threemf_path: str | None = None
    step_path: str | None = None
    stl_path: str | None = None
    parts_dir: str | None = None
    parts: list[dict[str, Any]] = field(default_factory=list)
    viewer_pushed: bool = False
    viewer_reason: str = ""
    viewer_url: str | None = None
    error: str | None = None
    traceback: str | None = None


def execute_model_script(
    model_path: Path,
    out_dir: Path,
    stem: str,
    *,
    timeout_s: int = 30,
    push_viewer: bool = True,
    viewer_host: str = "127.0.0.1",
    viewer_port: int = 3939,
    require_params: bool = False,
) -> ExecutionResult:
    """Execute a model.py script inside an isolated worker subprocess with hard timeout."""
    if not model_path.is_file():
        return ExecutionResult(ok=False, error=f"Model script not found: {model_path}")

    source = model_path.read_text(encoding="utf-8")
    ast_check = validate_script_ast(source, require_params=require_params)
    if not ast_check.valid:
        return ExecutionResult(
            ok=False,
            error="AST validation failed: " + "; ".join(ast_check.errors),
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        result_json = Path(tmpdir) / "worker_result.json"
        cmd = [
            sys.executable,
            "-m",
            "partsmith.cadkit._worker",
            "--model",
            str(model_path),
            "--out-dir",
            str(out_dir),
            "--stem",
            stem,
            "--result-json",
            str(result_json),
            "--viewer-host",
            viewer_host,
            "--viewer-port",
            str(viewer_port),
        ]
        if not push_viewer:
            cmd.append("--no-viewer")

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return ExecutionResult(
                ok=False,
                error=f"Script execution timed out after {timeout_s}s.",
            )

        if result_json.is_file():
            payload = json.loads(result_json.read_text(encoding="utf-8"))
            return ExecutionResult(**payload)

        stderr_msg = (proc.stderr or proc.stdout or "").strip()
        return ExecutionResult(
            ok=False,
            error=f"Worker crashed (exit code {proc.returncode}): {stderr_msg or 'unknown error'}",
        )
