"""Unit tests for Gate 1 deterministic math linter."""

from __future__ import annotations

import trimesh

import partsmith.cadkit as ck
from partsmith.config import PrinterProfile
from partsmith.linter import lint_assembly_meshes


def _profile() -> PrinterProfile:
    return PrinterProfile(
        name="test_04mm",
        nozzle_mm=0.4,
        layer_height_mm=0.2,
        max_overhang_deg=45.0,
        min_wall_mm=1.2,
        clearance_mm=0.25,
        bed_x_mm=256.0,
        bed_y_mm=256.0,
        bed_z_mm=256.0,
        min_bed_contact_mm2=25.0,
        overhang_area_warn_mm2=5.0,
        overhang_area_error_mm2=25.0,
    )


def test_clean_box_passes_gate1() -> None:
    part = ck.box("block", 30.0, 20.0, 15.0)
    report = lint_assembly_meshes({"block": part.to_trimesh()}, _profile())
    assert report.passed, report.issues
    assert report.error_count == 0
    assert report.bed_contact_area_mm2 == pytest_approx(600.0, 5.0)
    assert report.overhang_area_mm2 == 0.0
    assert report.estimated_min_wall_mm is not None and report.estimated_min_wall_mm >= 14.0


def pytest_approx(val: float, abs_tol: float) -> object:
    import pytest

    return pytest.approx(val, abs=abs_tol)


def test_non_watertight_mesh_fails() -> None:
    box = trimesh.creation.box(extents=(20, 20, 20))
    box.apply_translation([0, 0, 10])
    # Drop one triangle to make mesh open / non-watertight
    broken = trimesh.Trimesh(vertices=box.vertices, faces=box.faces[:-1], process=False)
    report = lint_assembly_meshes({"open_box": broken}, _profile())
    assert not report.passed
    assert any(i.code == "not_watertight" for i in report.issues)


def test_disconnected_bodies_and_floating_part_fail() -> None:
    b1 = trimesh.creation.box(extents=(10, 10, 10))
    b1.apply_translation([0, 0, 5])
    b2 = trimesh.creation.box(extents=(10, 10, 10))
    b2.apply_translation([30, 0, 5])
    combined = trimesh.util.concatenate([b1, b2])

    rep_bodies = lint_assembly_meshes({"split_part": combined}, _profile())
    assert not rep_bodies.passed
    assert any(i.code == "floating_bodies" for i in rep_bodies.issues)

    # Multi-part floating above nothing
    floating = trimesh.creation.box(extents=(10, 10, 10))
    floating.apply_translation([40, 0, 25])
    rep_float = lint_assembly_meshes({"base": b1, "floater": floating}, _profile())
    assert not rep_float.passed
    assert any(i.code == "floating_part" and i.part == "floater" for i in rep_float.issues)


def test_stacked_multi_part_assembly_passes() -> None:
    base = ck.box("base_plate", 40, 40, 4)
    wall = ck.place(ck.box("vertical_wall", 4, 40, 25), x=-18, z=4)
    report = lint_assembly_meshes(
        {"base_plate": base.to_trimesh(), "vertical_wall": wall.to_trimesh()},
        _profile(),
    )
    assert report.passed, report.issues


def test_below_bed_and_exceeds_build_volume() -> None:
    sunk = ck.place(ck.box("sunk", 20, 20, 10), z=-2.0)
    rep_sunk = lint_assembly_meshes({"sunk": sunk.to_trimesh()}, _profile())
    assert not rep_sunk.passed
    assert any(i.code == "below_build_plate" for i in rep_sunk.issues)

    huge = ck.box("huge", 300, 20, 10)
    rep_huge = lint_assembly_meshes({"huge": huge.to_trimesh()}, _profile())
    assert not rep_huge.passed
    assert any(i.code == "exceeds_build_volume" for i in rep_huge.issues)


def test_overhang_90deg_fails_while_teardrop_passes() -> None:
    stem = ck.box("stem", 10, 10, 15)
    cap = ck.place(ck.box("cap", 40, 40, 4), z=15)
    t_shape = ck.add(stem, cap, name="inverted_t")
    rep_bad = lint_assembly_meshes({"inverted_t": t_shape.to_trimesh()}, _profile())
    assert not rep_bad.passed
    assert any(i.code == "overhang_exceeds_limit" and i.severity == "error" for i in rep_bad.issues)

    # 45-degree teardrop hole in horizontal face should have zero unsupported overhang
    wall = ck.box("wall", 10, 30, 30)
    wall_td = ck.hole(wall, "+X", dia=8.0, pos=(0.0, 0.0), teardrop=True)
    rep_td = lint_assembly_meshes({"wall": wall_td.to_trimesh()}, _profile())
    assert rep_td.passed, rep_td.issues


def test_thin_wall_fails_and_thick_wall_passes() -> None:
    thin = ck.shell(ck.box("thin_cup", 24, 24, 20), open_faces="+Z", thickness=0.6)
    rep_thin = lint_assembly_meshes({"thin_cup": thin.to_trimesh()}, _profile())
    assert not rep_thin.passed
    assert any(i.code == "thin_wall" and i.part == "thin_cup" for i in rep_thin.issues)

    thick = ck.shell(ck.box("thick_cup", 24, 24, 20), open_faces="+Z", thickness=2.0)
    rep_thick = lint_assembly_meshes({"thick_cup": thick.to_trimesh()}, _profile())
    assert rep_thick.passed, rep_thick.issues
