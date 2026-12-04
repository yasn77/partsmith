"""3D-printing mechanical features (teardrop holes, counterbores, bosses, fillets, shells)."""

from __future__ import annotations

import math
from collections.abc import Sequence

from build123d import (
    Align,
    Axis,
    Cylinder,
    Edge,
    Kind,
    Location,
    Plane,
    Vector,
    Wire,
    chamfer,
    extrude,
    fillet,
    make_face,
    offset,
)

from partsmith.cadkit.types import CadKitError, CadPart

HEATSET_INSERTS: dict[str, dict[str, float]] = {
    "M2": {"hole_dia": 3.2, "boss_od": 6.4},
    "M2.5": {"hole_dia": 4.0, "boss_od": 7.6},
    "M3": {"hole_dia": 4.0, "boss_od": 8.0},
    "M4": {"hole_dia": 5.6, "boss_od": 10.4},
    "M5": {"hole_dia": 6.4, "boss_od": 12.0},
}

_FACE_ALIASES: dict[str, str] = {
    "+Z": "+Z",
    "TOP": "+Z",
    "-Z": "-Z",
    "BOTTOM": "-Z",
    "+X": "+X",
    "RIGHT": "+X",
    "-X": "-X",
    "LEFT": "-X",
    "+Y": "+Y",
    "BACK": "+Y",
    "-Y": "-Y",
    "FRONT": "-Y",
}


def _normalize_face(face: str) -> str:
    key = face.strip().upper()
    if key not in _FACE_ALIASES:
        raise CadKitError(
            f"Unknown face {face!r}. Expected +Z/-Z/+X/-X/+Y/-Y or "
            "top/bottom/left/right/front/back."
        )
    return _FACE_ALIASES[key]


def _make_teardrop_wire(radius: float) -> Wire:
    """Create a 2D teardrop wire on XY with apex at +Y (becomes +Z when oriented)."""
    t = radius / math.sqrt(2.0)
    arc = Edge.make_three_point_arc(
        Vector(-t, t, 0.0),
        Vector(0.0, -radius, 0.0),
        Vector(t, t, 0.0),
    )
    edge_right = Edge.make_line(Vector(t, t, 0.0), Vector(0.0, radius * math.sqrt(2.0), 0.0))
    edge_left = Edge.make_line(Vector(0.0, radius * math.sqrt(2.0), 0.0), Vector(-t, t, 0.0))
    return Wire([arc, edge_right, edge_left])


def _build_hole_cutter(
    part: CadPart,
    face_norm: str,
    dia: float,
    depth: float | None,
    pos: tuple[float, float],
    teardrop: bool,
) -> object:
    """Build a build123d Solid cutter positioned on the specified bounding-box face."""
    if dia <= 0.0:
        raise CadKitError(f"Hole diameter must be > 0, got {dia!r}.")
    bmin, bmax = part.bounds
    cx, cy, cz = part.center
    sx, sy, sz = part.size
    u, v = float(pos[0]), float(pos[1])
    radius = float(dia) * 0.5
    overcut = 0.5

    if face_norm in ("+Z", "-Z"):
        cut_depth = (sz + 1.0) if depth is None else float(depth)
        if cut_depth <= 0.0:
            raise CadKitError(f"Hole depth must be > 0, got {depth!r}.")
        total_len = cut_depth + overcut
        cyl = Cylinder(
            radius=radius, height=total_len, align=(Align.CENTER, Align.CENTER, Align.MIN)
        )
        if face_norm == "+Z":
            loc = Location((cx + u, cy + v, bmax[2] - cut_depth))
        else:
            loc = Location((cx + u, cy + v, bmin[2] - overcut))
        return loc * cyl

    # Horizontal faces (+X, -X, +Y, -Y): pos=(u, v) where v is Z offset, teardrop apex -> +Z
    axis_size = sx if face_norm in ("+X", "-X") else sy
    cut_depth = (axis_size + 1.0) if depth is None else float(depth)
    if cut_depth <= 0.0:
        raise CadKitError(f"Hole depth must be > 0, got {depth!r}.")
    total_len = cut_depth + overcut

    if teardrop:
        profile = make_face(_make_teardrop_wire(radius))
        base_cutter = extrude(profile, amount=total_len)
    else:
        base_cutter = Cylinder(
            radius=radius, height=total_len, align=(Align.CENTER, Align.CENTER, Align.MIN)
        )

    # Orient local +Z -> inward normal and local +Y -> world +Z so teardrop apex points up
    if face_norm == "+X":
        # +Z -> -X, +Y -> +Z via Plane(origin, x_dir=(0, -1, 0), z_dir=(-1, 0, 0))
        plane = Plane(
            origin=(bmax[0] + overcut, cy + u, cz + v),
            x_dir=(0, -1, 0),
            z_dir=(-1, 0, 0),
        )
    elif face_norm == "-X":
        plane = Plane(
            origin=(bmin[0] - overcut, cy + u, cz + v),
            x_dir=(0, 1, 0),
            z_dir=(1, 0, 0),
        )
    elif face_norm == "+Y":
        plane = Plane(
            origin=(cx + u, bmax[1] + overcut, cz + v),
            x_dir=(1, 0, 0),
            z_dir=(0, -1, 0),
        )
    else:  # "-Y"
        plane = Plane(
            origin=(cx + u, bmin[1] - overcut, cz + v),
            x_dir=(-1, 0, 0),
            z_dir=(0, 1, 0),
        )
    return plane * base_cutter


def heatset_boss(
    name: str,
    m_size: str = "M3",
    h: float = 6.0,
    *,
    od: float | None = None,
    hole_depth: float | None = None,
) -> CadPart:
    """Create a cylindrical heat-set threaded insert boss resting on z = 0."""
    key = m_size.strip().upper()
    if key not in HEATSET_INSERTS:
        raise CadKitError(
            f"Unsupported heatset insert size {m_size!r}. Valid: {sorted(HEATSET_INSERTS)}."
        )
    hf = float(h)
    if hf <= 0.0:
        raise CadKitError(f"heatset_boss height h must be > 0, got {h!r}.")
    spec = HEATSET_INSERTS[key]
    boss_od = float(od) if od is not None else spec["boss_od"]
    hole_dia = spec["hole_dia"]
    if boss_od <= hole_dia:
        raise CadKitError(f"Boss OD ({boss_od}) must exceed insert hole diameter ({hole_dia}).")
    hd = float(hole_depth) if hole_depth is not None else max(hf - 1.5, hf * 0.75)

    outer = Cylinder(radius=boss_od * 0.5, height=hf, align=(Align.CENTER, Align.CENTER, Align.MIN))
    bore = Location((0.0, 0.0, hf - hd)) * Cylinder(
        radius=hole_dia * 0.5, height=hd + 0.5, align=(Align.CENTER, Align.CENTER, Align.MIN)
    )
    try:
        shape = outer - bore
    except Exception as exc:
        raise CadKitError(f"heatset_boss boolean failed for {name!r}: {exc}") from exc
    return CadPart(name=name, _shape=shape)


def hole(
    part: CadPart,
    face: str,
    dia: float,
    depth: float | None = None,
    pos: tuple[float, float] = (0.0, 0.0),
    teardrop: bool = False,
) -> CadPart:
    """Cut a circular (or 45-deg horizontal teardrop) hole into a part face."""
    face_norm = _normalize_face(face)
    cutter = _build_hole_cutter(part, face_norm, dia, depth, pos, teardrop)
    try:
        new_shape = part.shape - cutter
    except Exception as exc:
        raise CadKitError(f"hole cut failed on {part.name!r}: {exc}") from exc
    return CadPart(name=part.name, _shape=new_shape)


def counterbore(
    part: CadPart,
    face: str,
    bore_d: float,
    bore_depth: float,
    hole_d: float,
    depth: float | None = None,
    pos: tuple[float, float] = (0.0, 0.0),
) -> CadPart:
    """Cut a concentric counterbore and through/blind clearance hole into a part face."""
    if bore_d <= hole_d:
        raise CadKitError(f"bore_d ({bore_d}) must be > hole_d ({hole_d}).")
    face_norm = _normalize_face(face)
    bore_cutter = _build_hole_cutter(part, face_norm, bore_d, bore_depth, pos, teardrop=False)
    hole_cutter = _build_hole_cutter(part, face_norm, hole_d, depth, pos, teardrop=False)
    try:
        new_shape = (part.shape - hole_cutter) - bore_cutter
    except Exception as exc:
        raise CadKitError(f"counterbore cut failed on {part.name!r}: {exc}") from exc
    return CadPart(name=part.name, _shape=new_shape)


def _select_edges(part: CadPart, axis: str | None, selector: str) -> list[Edge]:
    edges = part.shape.edges()
    if axis is not None:
        axis_map = {"X": Axis.X, "Y": Axis.Y, "Z": Axis.Z}
        ax_key = axis.strip().upper()
        if ax_key not in axis_map:
            raise CadKitError(f"axis must be 'X', 'Y', 'Z', or None, got {axis!r}.")
        edges = edges.filter_by(axis_map[ax_key])

    sel = selector.strip().lower()
    if sel == "all":
        selected = list(edges)
    elif sel == "top":
        grouped = edges.group_by(Axis.Z)
        selected = list(grouped[-1]) if grouped else []
    elif sel == "bottom":
        grouped = edges.group_by(Axis.Z)
        selected = list(grouped[0]) if grouped else []
    else:
        raise CadKitError(f"selector must be 'all', 'top', or 'bottom', got {selector!r}.")

    if not selected:
        raise CadKitError(
            f"No edges matched axis={axis!r}, selector={selector!r} on part {part.name!r}."
        )
    return selected


def fillet_edges(
    part: CadPart,
    axis: str | None = None,
    r: float = 1.0,
    selector: str = "all",
) -> CadPart:
    """Fillet selected edges of a B-Rep part by radius r (mm)."""
    rf = float(r)
    if rf <= 0.0:
        raise CadKitError(f"Fillet radius must be > 0, got {r!r}.")
    edges = _select_edges(part, axis, selector)
    try:
        new_shape = fillet(edges, radius=rf)
    except Exception as exc:
        raise CadKitError(
            f"fillet_edges(r={rf}, axis={axis!r}, selector={selector!r}) failed on "
            f"{part.name!r} (radius may exceed wall thickness or edge length): {exc}"
        ) from exc
    return CadPart(name=part.name, _shape=new_shape)


def chamfer_edges(
    part: CadPart,
    axis: str | None = None,
    r: float = 0.6,
    selector: str = "all",
) -> CadPart:
    """Chamfer selected edges of a B-Rep part by length r (mm)."""
    rf = float(r)
    if rf <= 0.0:
        raise CadKitError(f"Chamfer length must be > 0, got {r!r}.")
    edges = _select_edges(part, axis, selector)
    try:
        new_shape = chamfer(edges, length=rf)
    except Exception as exc:
        raise CadKitError(
            f"chamfer_edges(r={rf}, axis={axis!r}, selector={selector!r}) failed on "
            f"{part.name!r}: {exc}"
        ) from exc
    return CadPart(name=part.name, _shape=new_shape)


def chamfer_base(part: CadPart, r: float = 0.4) -> CadPart:
    """Apply an elephant's-foot compensation chamfer to bottom edges at min_z."""
    rf = float(r)
    if rf <= 0.0:
        raise CadKitError(f"chamfer_base length must be > 0, got {r!r}.")
    min_z = part.bounds[0][2]
    tol = 0.05
    base_edges = [
        e
        for e in part.shape.edges()
        if e.bounding_box().min.Z <= min_z + tol and e.bounding_box().max.Z <= min_z + tol
    ]
    if not base_edges:
        raise CadKitError(f"No bottom-face edges found at z={min_z:.3f} on {part.name!r}.")
    try:
        new_shape = chamfer(base_edges, length=rf)
    except Exception as exc:
        raise CadKitError(f"chamfer_base(r={rf}) failed on {part.name!r}: {exc}") from exc
    return CadPart(name=part.name, _shape=new_shape)


def shell(
    part: CadPart,
    open_faces: str | Sequence[str] = "+Z",
    thickness: float = 2.0,
) -> CadPart:
    """Hollow a B-Rep solid inward by wall thickness, removing the specified outer face(s)."""
    tf = float(thickness)
    if tf <= 0.0:
        raise CadKitError(f"shell thickness must be > 0, got {thickness!r}.")

    face_specs = [open_faces] if isinstance(open_faces, str) else list(open_faces)
    if not face_specs:
        raise CadKitError("shell requires at least one open face direction.")

    all_faces = part.shape.faces()
    openings = []
    axis_lookup = {
        "+Z": (Axis.Z, -1),
        "-Z": (Axis.Z, 0),
        "+X": (Axis.X, -1),
        "-X": (Axis.X, 0),
        "+Y": (Axis.Y, -1),
        "-Y": (Axis.Y, 0),
    }
    for spec in face_specs:
        norm = _normalize_face(spec)
        ax, idx = axis_lookup[norm]
        sorted_faces = all_faces.sort_by(ax)
        if not sorted_faces:
            raise CadKitError(f"Part {part.name!r} has no faces to open.")
        openings.append(sorted_faces[idx])

    try:
        new_shape = offset(part.shape, amount=-tf, openings=openings, kind=Kind.ARC)
    except Exception:
        try:
            new_shape = offset(part.shape, amount=-tf, openings=openings, kind=Kind.INTERSECTION)
        except Exception as exc:
            raise CadKitError(
                f"shell(open_faces={open_faces!r}, thickness={tf}) failed on {part.name!r} "
                "(tip: apply shell() before small fillets/chamfers): "
                f"{exc}"
            ) from exc
    return CadPart(name=part.name, _shape=new_shape)
