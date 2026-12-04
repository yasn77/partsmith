"""Isolated subprocess worker for executing model.py and exporting geometry."""

from __future__ import annotations

import argparse
import builtins
import inspect
import json
import math
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy

import partsmith.cadkit as cadkit
from partsmith.cadkit.export import export_assembly
from partsmith.cadkit.sandbox import validate_script_ast
from partsmith.cadkit.types import CadAssembly, CadKitError, CadPart
from partsmith.cadkit.viewer import push_to_viewer

_SAFE_BUILTIN_NAMES = (
    "abs",
    "all",
    "any",
    "bool",
    "dict",
    "enumerate",
    "float",
    "frozenset",
    "int",
    "isinstance",
    "len",
    "list",
    "map",
    "max",
    "min",
    "pow",
    "print",
    "range",
    "reversed",
    "round",
    "set",
    "sorted",
    "str",
    "sum",
    "tuple",
    "zip",
    "Exception",
    "ValueError",
    "TypeError",
)


def _restricted_import(
    name: str,
    globals_dict: dict[str, Any] | None = None,
    locals_dict: dict[str, Any] | None = None,
    fromlist: tuple[str, ...] = (),
    level: int = 0,
) -> Any:
    if level != 0:
        raise ImportError("Relative imports are disallowed in model scripts.")
    if name == "cadkit" or name.startswith("cadkit."):
        # Expose cadkit as top-level alias for partsmith.cadkit
        if name == "cadkit":
            return cadkit
        sub = name.replace("cadkit.", "partsmith.cadkit.", 1)
        return builtins.__import__(sub, globals_dict, locals_dict, fromlist, level)
    if name in {"math", "numpy", "partsmith.cadkit"} or name.startswith("partsmith.cadkit."):
        return builtins.__import__(name, globals_dict, locals_dict, fromlist, level)
    raise ImportError(f"Import '{name}' is blocked by sandbox.")


def _make_safe_builtins() -> dict[str, Any]:
    safe = {k: getattr(builtins, k) for k in _SAFE_BUILTIN_NAMES}
    safe["__import__"] = _restricted_import
    return safe


def _coerce_assembly(raw: Any) -> CadAssembly:
    if isinstance(raw, CadAssembly):
        return raw
    if isinstance(raw, CadPart):
        return CadAssembly(name=raw.name, parts=[raw])
    if isinstance(raw, (list, tuple)):
        return cadkit.assemble(*raw)
    raise CadKitError(
        "model.py must return a CadAssembly, CadPart, or list of CadPart from build() "
        "(or set module-level `assembly` or `result`)."
    )


def _run_model(
    model_path: Path,
    out_dir: Path,
    stem: str,
    viewer_host: str,
    viewer_port: int,
    no_viewer: bool,
) -> dict[str, Any]:
    source = model_path.read_text(encoding="utf-8")
    ast_res = validate_script_ast(source, require_params=False)
    if not ast_res.valid:
        return {"ok": False, "error": "; ".join(ast_res.errors)}

    # Ensure `import cadkit` works cleanly inside model.py without sys.modules mutation leaks
    sys.modules.setdefault("cadkit", cadkit)

    namespace: dict[str, Any] = {
        "__builtins__": _make_safe_builtins(),
        "__name__": "__partsmith_model__",
        "math": math,
        "np": numpy,
    }
    compiled = compile(source, str(model_path), "exec")
    exec(compiled, namespace, namespace)  # noqa: S102 - executed inside AST-validated isolated process

    if callable(namespace.get("build")):
        fn = namespace["build"]
        sig = inspect.signature(fn)
        if len(sig.parameters) == 1 and "PARAMS" in namespace:
            raw = fn(namespace["PARAMS"])
        elif len(sig.parameters) == 0:
            raw = fn()
        else:
            raw = fn(namespace["PARAMS"]) if "PARAMS" in namespace else fn()
    elif "assembly" in namespace:
        raw = namespace["assembly"]
    elif "result" in namespace:
        raw = namespace["result"]
    else:
        raise CadKitError(
            "model.py must define a build() function or module-level `assembly` / `result`."
        )

    assembly = _coerce_assembly(raw)
    exported = export_assembly(assembly, out_dir=out_dir, stem=stem)

    if no_viewer:
        v_pushed, v_reason, v_url = False, "skipped (--no-viewer)", None
    else:
        v_status = push_to_viewer(assembly, host=viewer_host, port=viewer_port)
        v_pushed, v_reason, v_url = v_status.pushed, v_status.reason, v_status.url

    return {
        "ok": True,
        "assembly_name": assembly.name,
        "threemf_path": exported.threemf_path,
        "step_path": exported.step_path,
        "stl_path": exported.stl_path,
        "parts_dir": exported.parts_dir,
        "parts": [
            {
                "name": p.name,
                "color": p.color,
                "kind": p.kind,
                "bounds_min": p.bounds_min,
                "bounds_max": p.bounds_max,
                "size_mm": p.size_mm,
                "volume_mm3": p.volume_mm3,
                "stl_path": p.stl_path,
            }
            for p in exported.parts
        ],
        "viewer_pushed": v_pushed,
        "viewer_reason": v_reason,
        "viewer_url": v_url,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="partsmith isolated cadkit worker")
    parser.add_argument("--model", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--stem", required=True)
    parser.add_argument("--result-json", required=True)
    parser.add_argument("--viewer-host", default="127.0.0.1")
    parser.add_argument("--viewer-port", type=int, default=3939)
    parser.add_argument("--no-viewer", action="store_true")
    args = parser.parse_args(argv)

    result_path = Path(args.result_json)
    try:
        payload = _run_model(
            model_path=Path(args.model),
            out_dir=Path(args.out_dir),
            stem=args.stem,
            viewer_host=args.viewer_host,
            viewer_port=args.viewer_port,
            no_viewer=args.no_viewer,
        )
    except Exception as exc:
        payload = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }

    result_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0 if payload.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
