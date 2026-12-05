"""Unit tests for the cadkit micro-DSL."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import trimesh

import partsmith.cadkit as ck
import partsmith.cadkit.viewer as viewer_mod
from partsmith.cadkit.types import CadKitError


def test_primitives_rest_on_z0_and_watertight() -> None:
    parts = [
        ck.box("p_box", 20, 10, 8),
        ck.cylinder("p_cyl", 6, 12),
        ck.cone("p_cone", 8, 3, 14),
        ck.sphere("p_sph", 5),
        ck.sketch_extrude("p_ext", [(-5, -5), (5, -5), (5, 5), (-5, 5)], 6),
        ck.revolve("p_rev", [(2, 0), (8, 0), (8, 10), (4, 10), (4, 4), (2, 4)], angle=360),
    ]
    for part in parts:
        bmin, _ = part.bounds
        assert bmin[2] == pytest.approx(0.0, abs=1e-3), f"{part.name} did not rest on z=0"
        assert part.label == part.name
        assert part.shape.label == part.name
        mesh = part.to_trimesh()
        assert mesh.is_watertight, f"{part.name} mesh is not watertight"
        assert mesh.is_volume, f"{part.name} mesh is not a valid volume"


def test_heatset_boss_dimensions_and_volume() -> None:
    boss = ck.heatset_boss("m3_boss", m_size="M3", h=8.0)
    assert boss.size == pytest.approx((8.0, 8.0, 8.0), abs=0.05)
    assert boss.bounds[0][2] == pytest.approx(0.0, abs=1e-3)
    mesh = boss.to_trimesh()
    assert mesh.is_watertight
    # Volume should be less than solid cylinder because of the insert bore
    solid_vol = math.pi * (4.0**2) * 8.0
    assert boss.volume < solid_vol


def test_holes_teardrop_and_counterbore() -> None:
    plate = ck.box("wall", 12, 30, 30)
    with_teardrop = ck.hole(plate, "+X", dia=6.0, pos=(0.0, 0.0), teardrop=True)
    assert with_teardrop.name == "wall"
    assert with_teardrop.volume < plate.volume
    assert with_teardrop.to_trimesh().is_watertight

    base = ck.box("flange", 30, 30, 10)
    cb = ck.counterbore(base, "+Z", bore_d=8.0, bore_depth=4.0, hole_d=4.5)
    assert cb.name == "flange"
    assert cb.volume < base.volume
    assert cb.to_trimesh().is_watertight


def test_fillets_chamfers_and_shell() -> None:
    b = ck.box("enclosure", 40, 30, 20)
    b = ck.fillet_edges(b, axis="Z", r=4.0)
    hollow = ck.shell(b, open_faces="+Z", thickness=2.0)
    hollow = ck.chamfer_base(hollow, r=0.4)
    assert hollow.name == "enclosure"
    assert hollow.volume < b.volume
    assert hollow.to_trimesh().is_watertight

    with pytest.raises(CadKitError):
        ck.fillet_edges(ck.box("tiny", 4, 4, 4), r=5.0)


def test_compose_patterns_mirror_and_assemble() -> None:
    post = ck.cylinder("post", r=2.5, h=10.0)
    lin = ck.pattern_linear(post, axis="X", count=3, spacing=12.0, centered=True)
    assert [p.name for p in lin] == ["post_0", "post_1", "post_2"]
    assert lin[0].center[0] == pytest.approx(-12.0, abs=1e-3)
    assert lin[2].center[0] == pytest.approx(12.0, abs=1e-3)

    ring = ck.pattern_polar(ck.cylinder("lug", r=2.0, h=5.0), count=4, radius=10.0)
    assert len(ring) == 4
    assert ring[0].center[0] == pytest.approx(10.0, abs=1e-3)

    shifted = ck.place(ck.box("tab", 6, 6, 4), x=15.0)
    mir = ck.mirror(shifted, plane="YZ", name="tab_left")
    assert mir.center[0] == pytest.approx(-15.0, abs=1e-3)
    assert mir.volume == pytest.approx(shifted.volume, abs=0.5)

    asm = ck.assemble(shifted, mir, lin)
    assert len(asm.parts) == 5

    with pytest.raises(CadKitError):
        ck.assemble(ck.box("dup", 5, 5, 5), ck.box("dup", 6, 6, 6))


def test_hybrid_mesh_import_and_manifold_boolean(tmp_path: Path) -> None:
    raw = trimesh.creation.icosphere(subdivisions=2, radius=10.0)
    stl_path = tmp_path / "organic.stl"
    raw.export(str(stl_path))

    org = ck.import_mesh("organic_head", stl_path, target_height_mm=20.0, ground=True)
    assert org.kind == "mesh"
    assert org.bounds[0][2] == pytest.approx(0.0, abs=1e-3)
    assert org.size[2] == pytest.approx(20.0, abs=0.2)

    base = ck.cylinder("plinth", r=14.0, h=4.0)
    combined = ck.add(org, ck.place(base, z=0.0), name="sculpted_mount")
    assert combined.kind == "mesh"
    assert combined.name == "sculpted_mount"
    m = combined.to_trimesh()
    assert m.is_watertight
    assert m.is_volume


def test_push_to_viewer_prefers_ocp_viewer_and_passes_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asm = ck.assemble(ck.box("base_plate", 20.0, 20.0, 5.0), name="viewer_test")
    calls: dict[str, Any] = {}

    fake_ocp_viewer = ModuleType("ocp_viewer")
    fake_ocp_vscode = ModuleType("ocp_vscode")

    def set_port_viewer(port: int, host: str = "127.0.0.1") -> None:
        calls["viewer_set_port"] = (port, host)

    def show_viewer(*objs: Any, **kwargs: Any) -> None:
        calls["viewer_show"] = (len(objs), kwargs)

    def set_port_vscode(port: int) -> None:
        calls["vscode_set_port"] = port

    def show_vscode(*objs: Any, **kwargs: Any) -> None:
        calls["vscode_show"] = (len(objs), kwargs)

    fake_ocp_viewer.set_port = set_port_viewer  # type: ignore[attr-defined]
    fake_ocp_viewer.show = show_viewer  # type: ignore[attr-defined]
    fake_ocp_vscode.set_port = set_port_vscode  # type: ignore[attr-defined]
    fake_ocp_vscode.show = show_vscode  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "ocp_viewer", fake_ocp_viewer)
    monkeypatch.setitem(sys.modules, "ocp_vscode", fake_ocp_vscode)
    monkeypatch.setattr(viewer_mod, "_is_port_open", lambda host, port, timeout_s=0.3: True)

    status = viewer_mod.push_to_viewer(asm, host="100.114.237.4", port=3939)
    assert status.pushed is True
    assert status.reason == "ok"
    assert status.url == "http://100.114.237.4:3939"
    assert calls["viewer_set_port"] == (3939, "100.114.237.4")
    assert calls["viewer_show"][0] == 1
    assert calls["viewer_show"][1]["names"] == ["base_plate"]
    assert len(calls["viewer_show"][1]["colors"]) == 1
    assert "vscode_set_port" not in calls

    monkeypatch.setattr(viewer_mod, "_is_port_open", lambda host, port, timeout_s=0.3: False)
    offline = viewer_mod.push_to_viewer(asm, host="100.114.237.4", port=3939)
    assert offline.pushed is False
    assert "100.114.237.4:3939" in offline.reason
