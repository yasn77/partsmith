"""Spatial placement, mirroring, patterning, booleans, and assembly helpers."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import trimesh
from build123d import Location, Mode, Plane
from build123d import mirror as b3d_mirror

from partsmith.cadkit.mesh_bridge import mesh_boolean
from partsmith.cadkit.types import CadAssembly, CadKitError, CadPart


def place(
    part: CadPart,
    x: float = 0.0,
    y: float = 0.0,
    z: float = 0.0,
    rx: float = 0.0,
    ry: float = 0.0,
    rz: float = 0.0,
) -> CadPart:
    """Translate and/or rotate a part (Euler XYZ degrees) preserving its name."""
    xf, yf, zf = float(x), float(y), float(z)
    rxf, ryf, rzf = float(rx), float(ry), float(rz)
    if part.kind == "brep":
        loc = Location((xf, yf, zf), (rxf, ryf, rzf))
        return CadPart(name=part.name, _shape=loc * part.shape)

    mesh = part.to_trimesh()
    mat = trimesh.transformations.euler_matrix(
        math.radians(rxf), math.radians(ryf), math.radians(rzf), axes="sxyz"
    )
    mat[:3, 3] = [xf, yf, zf]
    mesh.apply_transform(mat)
    return CadPart(name=part.name, _mesh=mesh)


def mirror(
    part: CadPart,
    plane: str = "YZ",
    offset: float = 0.0,
    name: str | None = None,
) -> CadPart:
    """Mirror a part across XY, XZ, or YZ plane (optionally offset along its normal)."""
    p_key = plane.strip().upper()
    plane_map = {"XY": Plane.XY, "XZ": Plane.XZ, "YZ": Plane.YZ}
    if p_key not in plane_map:
        raise CadKitError(f"Mirror plane must be 'XY', 'XZ', or 'YZ', got {plane!r}.")
    pl = plane_map[p_key]
    if offset != 0.0:
        pl = pl.offset(float(offset))

    target_name = name or f"{part.name}_mirror"
    if part.kind == "brep":
        try:
            mirrored = b3d_mirror(part.shape, about=pl, mode=Mode.REPLACE)
        except Exception as exc:
            raise CadKitError(f"mirror failed on {part.name!r}: {exc}") from exc
        return CadPart(name=target_name, _shape=mirrored)

    mesh = part.to_trimesh()
    origin = tuple(float(c) for c in pl.origin)
    normal = tuple(float(c) for c in pl.z_dir)
    mat = trimesh.transformations.reflection_matrix(origin, normal)
    mesh.apply_transform(mat)
    mesh.invert()  # reflection flips face winding
    return CadPart(name=target_name, _mesh=mesh)


def pattern_linear(
    part: CadPart,
    axis: str = "X",
    count: int = 2,
    spacing: float = 10.0,
    centered: bool = False,
) -> list[CadPart]:
    """Create a linear pattern of uniquely named CadParts along X, Y, or Z."""
    if count < 1:
        raise CadKitError(f"pattern_linear count must be >= 1, got {count!r}.")
    ax = axis.strip().upper()
    if ax not in ("X", "Y", "Z"):
        raise CadKitError(f"pattern_linear axis must be 'X', 'Y', or 'Z', got {axis!r}.")
    sp = float(spacing)
    start_offset = -0.5 * (count - 1) * sp if centered else 0.0

    out: list[CadPart] = []
    for idx in range(count):
        delta = start_offset + idx * sp
        kwargs = {"x": 0.0, "y": 0.0, "z": 0.0}
        kwargs[ax.lower()] = delta
        moved = place(part, **kwargs).with_name(f"{part.name}_{idx}")
        out.append(moved)
    return out


def pattern_polar(
    part: CadPart,
    count: int = 4,
    radius: float = 10.0,
    axis: str = "Z",
    start_angle: float = 0.0,
) -> list[CadPart]:
    """Create a polar array of uniquely named CadParts around Z (or X/Y) at given radius."""
    if count < 1:
        raise CadKitError(f"pattern_polar count must be >= 1, got {count!r}.")
    ax = axis.strip().upper()
    if ax not in ("X", "Y", "Z"):
        raise CadKitError(f"pattern_polar axis must be 'X', 'Y', or 'Z', got {axis!r}.")

    r = float(radius)
    out: list[CadPart] = []
    for idx in range(count):
        ang_deg = float(start_angle) + (360.0 * idx / count)
        ang_rad = math.radians(ang_deg)
        c, s = math.cos(ang_rad) * r, math.sin(ang_rad) * r
        if ax == "Z":
            placed = place(part, x=c, y=s, rz=ang_deg)
        elif ax == "X":
            placed = place(part, y=c, z=s, rx=ang_deg)
        else:  # Y
            placed = place(part, x=c, z=s, ry=-ang_deg)
        out.append(placed.with_name(f"{part.name}_{idx}"))
    return out


def _normalize_operands(b: CadPart | Sequence[CadPart]) -> list[CadPart]:
    if isinstance(b, CadPart):
        return [b]
    items = list(b)
    if not items:
        raise CadKitError("Boolean operation requires at least one second operand.")
    return items


def _boolean_op(
    op: str,
    a: CadPart,
    b: CadPart | Sequence[CadPart],
    name: str | None,
) -> CadPart:
    others = _normalize_operands(b)
    target_name = name or a.name
    all_parts = [a, *others]

    if all(p.kind == "brep" for p in all_parts):
        try:
            acc = a.shape
            for item in others:
                if op == "union":
                    acc = acc + item.shape
                elif op == "difference":
                    acc = acc - item.shape
                elif op == "intersection":
                    acc = acc & item.shape
                else:
                    raise CadKitError(f"Unknown boolean op {op!r}.")
            return CadPart(name=target_name, _shape=acc)
        except CadKitError:
            raise
        except Exception as exc:
            raise CadKitError(f"B-Rep boolean '{op}' failed for {target_name!r}: {exc}") from exc

    return mesh_boolean(a, others, op=op, name=target_name)  # type: ignore[arg-type]


def add(a: CadPart, b: CadPart | Sequence[CadPart], name: str | None = None) -> CadPart:
    """Boolean union of part a with part(s) b, preserving a's name unless overridden."""
    return _boolean_op("union", a, b, name)


def cut(a: CadPart, b: CadPart | Sequence[CadPart], name: str | None = None) -> CadPart:
    """Boolean subtraction (a minus b), preserving a's name unless overridden."""
    return _boolean_op("difference", a, b, name)


def intersect(a: CadPart, b: CadPart | Sequence[CadPart], name: str | None = None) -> CadPart:
    """Boolean intersection (a & b), preserving a's name unless overridden."""
    return _boolean_op("intersection", a, b, name)


def _flatten_parts(items: Iterable[CadPart | Sequence[CadPart]]) -> list[CadPart]:
    flat: list[CadPart] = []
    for item in items:
        if isinstance(item, CadPart):
            flat.append(item)
        elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
            flat.extend(_flatten_parts(item))
        else:
            raise CadKitError(
                f"assemble expected CadPart or sequence of CadPart, got {type(item)}."
            )
    return flat


def assemble(*parts: CadPart | Sequence[CadPart], name: str = "assembly") -> CadAssembly:
    """Combine one or more uniquely named CadParts (or lists of parts) into a CadAssembly."""
    flat = _flatten_parts(parts)
    return CadAssembly(name=name, parts=flat)
