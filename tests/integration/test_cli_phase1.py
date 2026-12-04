"""Integration tests for Phase 1 CLI commands (build, check, inspect) and 3MF named parts."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

from typer.testing import CliRunner

from partsmith.cli import app

runner = CliRunner()

L_BRACKET_MODEL = """from cadkit import (
    assemble,
    box,
    chamfer_base,
    fillet_edges,
    hole,
    place,
    sketch_extrude,
)

PARAMS = {
    "width": 50.0,
    "depth": 35.0,
    "thickness": 4.0,
    "wall_height": 36.0,
    "m3_dia": 3.4,
    "side_hole_dia": 6.0,
}


def build(p):
    w = p["width"]
    d = p["depth"]
    t = p["thickness"]
    h = p["wall_height"]

    base = box("base_plate", w, d, t)
    base = fillet_edges(base, axis="Z", r=2.5)
    base = chamfer_base(base, r=0.4)
    base = hole(base, "+Z", dia=p["m3_dia"], pos=(-15.0, 0.0))
    base = hole(base, "+Z", dia=p["m3_dia"], pos=(15.0, 0.0))

    wall = box("vertical_wall", w, t, h - t)
    wall = place(wall, x=0.0, y=-(d * 0.5 - t * 0.5), z=t)
    wall = hole(wall, "+Y", dia=p["side_hole_dia"], pos=(0.0, 4.0), teardrop=True)

    # 45-degree triangular gusset rib connecting base_plate and vertical_wall
    gusset = sketch_extrude(
        "gusset_rib",
        [(0.0, 0.0), (14.0, 0.0), (0.0, 14.0)],
        h=4.0,
    )
    # Stand gusset upright in Y-Z plane at center X
    gusset = place(gusset, x=2.0, y=-(d * 0.5 - t), z=t, rx=90.0, ry=0.0, rz=90.0)

    return assemble(base, wall, gusset, name="l_bracket")
"""


def test_cli_build_inspect_check_and_3mf_labels(tmp_path: Path) -> None:
    part_dir = tmp_path / "l_bracket"
    part_dir.mkdir(parents=True)
    (part_dir / "model.py").write_text(L_BRACKET_MODEL, encoding="utf-8")

    # 1. partsmith build
    res_build = runner.invoke(app, ["build", str(part_dir), "--no-viewer"])
    assert res_build.exit_code == 0, res_build.output

    build_json = json.loads(res_build.stdout)
    assert build_json["status"] == "ok"
    assert build_json["lint"]["passed"] is True
    assert build_json["params"]["width"] == 50.0
    assert [p["name"] for p in build_json["parts"]] == [
        "base_plate",
        "vertical_wall",
        "gusset_rib",
    ]

    threemf = Path(build_json["exports"]["3mf"])
    step = Path(build_json["exports"]["step"])
    stl = Path(build_json["exports"]["stl"])
    preview = Path(build_json["exports"]["preview_png"])
    manifest_file = part_dir / "manifest.json"

    assert threemf.is_file()
    assert step.is_file()
    assert stl.is_file()
    assert preview.is_file()
    assert manifest_file.is_file()

    # Verify 3D/3dmodel.model inside .3mf preserves all part labels
    with zipfile.ZipFile(threemf, "r") as zf:
        model_entry = next((n for n in zf.namelist() if n.lower() == "3d/3dmodel.model"), None)
        assert model_entry is not None, f"3dmodel.model missing in {zf.namelist()}"
        xml_text = zf.read(model_entry).decode("utf-8", errors="replace")
        for label in ("base_plate", "vertical_wall", "gusset_rib"):
            assert label in xml_text, f"Part label {label!r} missing in 3MF XML"

    # 2. partsmith inspect
    res_inspect = runner.invoke(app, ["inspect", str(part_dir)])
    assert res_inspect.exit_code == 0
    inspect_json = json.loads(res_inspect.stdout)
    assert inspect_json["assembly_name"] == "l_bracket"
    assert len(inspect_json["parts"]) == 3

    # 3. partsmith check
    res_check = runner.invoke(app, ["check", str(part_dir)])
    assert res_check.exit_code == 0
    check_json = json.loads(res_check.stdout)
    assert check_json["status"] == "ok"
    assert check_json["lint"]["passed"] is True


def test_cli_build_exits_2_on_lint_failure_and_still_writes_artifacts(tmp_path: Path) -> None:
    part_dir = tmp_path / "thin_part"
    part_dir.mkdir(parents=True)
    (part_dir / "model.py").write_text(
        """from cadkit import assemble, box, shell

PARAMS = {"size": 24.0, "wall": 0.6}

def build(p):
    cup = shell(box("thin_cup", p["size"], p["size"], 18.0), open_faces="+Z", thickness=p["wall"])
    return assemble(cup)
""",
        encoding="utf-8",
    )
    res = runner.invoke(app, ["build", str(part_dir), "--no-viewer"])
    assert res.exit_code == 2
    payload = json.loads(res.stdout)
    assert payload["status"] == "lint_failed"
    assert payload["lint"]["passed"] is False
    assert Path(payload["exports"]["preview_png"]).is_file()
    assert (part_dir / "manifest.json").is_file()
