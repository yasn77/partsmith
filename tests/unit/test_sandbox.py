"""Unit tests for AST validation, PARAMS patching, and subprocess sandbox."""

from __future__ import annotations

from pathlib import Path

import pytest

from partsmith.cadkit.sandbox import (
    execute_model_script,
    extract_params,
    patch_params_ast,
    validate_script_ast,
)
from partsmith.cadkit.types import CadKitError


def test_ast_allowlist_and_forbidden_constructs() -> None:
    good = """
import math
from cadkit import box, assemble

PARAMS = {"w": 40.0, "d": 30.0, "h": 5.0}

def build(params):
    return assemble(box("base", params["w"], params["d"], params["h"]))
"""
    res = validate_script_ast(good, require_params=True)
    assert res.valid, res.errors
    assert res.has_params

    for bad_snippet in (
        "import os\n",
        "from subprocess import run\n",
        "x = open('/etc/passwd')\n",
        "x = eval('1+1')\n",
        "x = ().__class__\n",
        "f = getattr\n",
    ):
        r = validate_script_ast(bad_snippet)
        assert not r.valid, f"Expected AST rejection for: {bad_snippet!r}"

    missing_params = "from cadkit import box\nresult = box('b', 10, 10, 5)\n"
    assert validate_script_ast(missing_params, require_params=False).valid
    assert not validate_script_ast(missing_params, require_params=True).valid


def test_extract_and_patch_params_ast() -> None:
    src = """from cadkit import box, assemble

PARAMS = {
    "width": 50.0,
    "depth": 30.0,
    "thickness": 4.0,
}

def build(p):
    return assemble(box("plate", p["width"], p["depth"], p["thickness"]))
"""
    assert extract_params(src) == {"width": 50.0, "depth": 30.0, "thickness": 4.0}
    patched = patch_params_ast(src, {"width": 65.0, "thickness": 6.0})
    assert extract_params(patched) == {"width": 65.0, "depth": 30.0, "thickness": 6.0}
    assert "def build(p):" in patched

    with pytest.raises(CadKitError):
        patch_params_ast(src, {"nonexistent_key": 10.0})


def test_execute_model_script_success_and_timeout(tmp_path: Path) -> None:
    model_file = tmp_path / "model.py"
    model_file.write_text(
        """from cadkit import box, assemble

PARAMS = {"w": 30.0, "d": 20.0, "h": 5.0}

def build(p):
    return assemble(box("plate", p["w"], p["d"], p["h"]))
""",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"
    res = execute_model_script(model_file, out_dir, "demo", timeout_s=20, push_viewer=False)
    assert res.ok, res.error
    assert res.threemf_path and Path(res.threemf_path).is_file()
    assert res.step_path and Path(res.step_path).is_file()
    assert res.stl_path and Path(res.stl_path).is_file()
    assert len(res.parts) == 1
    assert res.parts[0]["name"] == "plate"

    # Infinite loop timeout test
    slow_file = tmp_path / "slow.py"
    slow_file.write_text("while True:\n    pass\n", encoding="utf-8")
    slow_res = execute_model_script(
        slow_file, tmp_path / "out_slow", "slow", timeout_s=1, push_viewer=False
    )
    assert not slow_res.ok
    assert "timed out" in (slow_res.error or "").lower()
