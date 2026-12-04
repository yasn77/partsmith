"""Primitive solid constructors resting on z = 0 in millimeters."""

from __future__ import annotations

from collections.abc import Sequence

from build123d import (
    Align,
    Axis,
    Box,
    Cone,
    Cylinder,
    Location,
    Sphere,
    Vector,
    Wire,
    extrude,
    make_face,
)
from build123d import (
    revolve as b3d_revolve,
)

from partsmith.cadkit.types import CadKitError, CadPart


def _positive(val: float, field: str) -> float:
    f = float(val)
    if f <= 0.0:
        raise CadKitError(f"{field} must be > 0, got {val!r}.")
    return f


def box(name: str, w: float, d: float, h: float) -> CadPart:
    """Create a box of width w (X), depth d (Y), height h (Z) centered in X/Y on z = 0."""
    wf, df, hf = _positive(w, "w"), _positive(d, "d"), _positive(h, "h")
    shape = Box(wf, df, hf, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return CadPart(name=name, _shape=shape)


def cylinder(name: str, r: float, h: float) -> CadPart:
    """Create a vertical cylinder of radius r and height h centered in X/Y on z = 0."""
    rf, hf = _positive(r, "r"), _positive(h, "h")
    shape = Cylinder(radius=rf, height=hf, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return CadPart(name=name, _shape=shape)


def cone(name: str, r1: float, r2: float, h: float) -> CadPart:
    """Create a frustum/cone with bottom radius r1, top radius r2, height h on z = 0."""
    r1f, r2f = float(r1), float(r2)
    hf = _positive(h, "h")
    if r1f < 0.0 or r2f < 0.0 or (r1f + r2f) <= 0.0:
        raise CadKitError(f"Cone radii must be >= 0 with r1 + r2 > 0, got r1={r1}, r2={r2}.")
    shape = Cone(
        bottom_radius=r1f,
        top_radius=r2f,
        height=hf,
        align=(Align.CENTER, Align.CENTER, Align.MIN),
    )
    return CadPart(name=name, _shape=shape)


def sphere(name: str, r: float) -> CadPart:
    """Create a sphere of radius r centered in X/Y with its bottom pole at z = 0."""
    rf = _positive(r, "r")
    shape = Location((0.0, 0.0, rf)) * Sphere(radius=rf)
    return CadPart(name=name, _shape=shape)


def sketch_extrude(name: str, points: Sequence[tuple[float, float]], h: float) -> CadPart:
    """Extrude a closed 2D polygon [(x, y), ...] upward along +Z from z = 0 to z = h."""
    hf = _positive(h, "h")
    pts = [(float(p[0]), float(p[1])) for p in points]
    if len(pts) < 3:
        raise CadKitError("sketch_extrude requires at least 3 (x, y) points.")
    if pts[0] != pts[-1]:
        pts.append(pts[0])
    try:
        wire = Wire.make_polygon([Vector(x, y, 0.0) for x, y in pts])
        face = make_face(wire)
        shape = extrude(face, amount=hf)
    except Exception as exc:
        raise CadKitError(f"sketch_extrude failed for {name!r}: {exc}") from exc
    return CadPart(name=name, _shape=shape)


def revolve(
    name: str,
    profile_points: Sequence[tuple[float, float]],
    angle: float = 360.0,
) -> CadPart:
    """Revolve a 2D (r, z) profile (r >= 0) around the Z axis by angle degrees."""
    ang = float(angle)
    if ang <= 0.0 or ang > 360.0:
        raise CadKitError(f"revolve angle must be in (0, 360], got {angle!r}.")
    pts = [(float(p[0]), float(p[1])) for p in profile_points]
    if len(pts) < 3:
        raise CadKitError("revolve requires at least 3 (r, z) profile points.")
    if any(r < 0.0 for r, _ in pts):
        raise CadKitError("revolve profile radii (r) must all be >= 0.")
    if pts[0] != pts[-1]:
        pts.append(pts[0])
    try:
        wire = Wire.make_polygon([Vector(r, 0.0, z) for r, z in pts])
        face = make_face(wire)
        shape = b3d_revolve(face, axis=Axis.Z, revolution_arc=ang)
    except Exception as exc:
        raise CadKitError(f"revolve failed for {name!r}: {exc}") from exc
    return CadPart(name=name, _shape=shape)
