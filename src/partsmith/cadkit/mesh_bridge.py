"""Bridge between build123d B-Rep shapes and trimesh / manifold3d meshes."""

from __future__ import annotations

import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import trimesh
from build123d import export_stl

from partsmith.cadkit.types import CadKitError, CadPart


def _ensure_positive_float(val: float, label: str) -> float:
    fval = float(val)
    if fval <= 0.0:
        raise CadKitError(f"{label} must be > 0, got {val!r}.")
    return fval


def shape_to_trimesh(
    shape: object,
    tolerance: float = 0.05,
    angular_tolerance: float = 0.1,
) -> trimesh.Trimesh:
    """Convert a build123d Shape/Solid into a merged, watertight trimesh.Trimesh."""
    verts, tris = shape.tessellate(tolerance, angular_tolerance)  # type: ignore[attr-defined]
    if not verts or not tris:
        raise CadKitError("Tessellation produced an empty mesh.")

    v_arr = np.array([(v.X, v.Y, v.Z) for v in verts], dtype=np.float64)
    f_arr = np.array(tris, dtype=np.int64)

    mesh = trimesh.Trimesh(vertices=v_arr, faces=f_arr, process=False)
    mesh.merge_vertices(digits_vertex=5)
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    trimesh.repair.fix_normals(mesh)

    if not mesh.is_watertight:
        # Fallback through OCP STL exporter which welds B-Rep edge seams reliably
        with tempfile.TemporaryDirectory() as tmpdir:
            stl_path = Path(tmpdir) / "fallback.stl"
            export_stl(
                shape, str(stl_path), tolerance=tolerance, angular_tolerance=angular_tolerance
            )
            loaded = trimesh.load(str(stl_path), force="mesh")
            if isinstance(loaded, trimesh.Trimesh):
                loaded.merge_vertices(digits_vertex=5)
                loaded.update_faces(loaded.nondegenerate_faces())
                loaded.update_faces(loaded.unique_faces())
                loaded.remove_unreferenced_vertices()
                trimesh.repair.fix_normals(loaded)
                if loaded.is_watertight or loaded.volume > 0:
                    mesh = loaded

    return mesh


def import_mesh(
    name: str,
    path: str | Path,
    *,
    scale: float = 1.0,
    target_height_mm: float | None = None,
    up_axis: Literal["Z", "Y"] = "Z",
    ground: bool = True,
) -> CadPart:
    """Load an STL/GLB/OBJ/3MF mesh into a Z-up, millimeter-scaled CadPart."""
    src = Path(path).expanduser()
    if not src.is_file():
        raise CadKitError(f"Mesh file not found: {src}")

    loaded = trimesh.load(str(src), force="mesh")
    if isinstance(loaded, trimesh.Scene):
        geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not geoms:
            raise CadKitError(f"Mesh file {src} contains no triangle meshes.")
        mesh = trimesh.util.concatenate(geoms)
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded.copy()
    else:
        raise CadKitError(f"Unsupported mesh object type loaded from {src}: {type(loaded)}")

    if mesh.is_empty:
        raise CadKitError(f"Loaded mesh from {src} is empty.")

    mesh.merge_vertices()
    trimesh.repair.fix_normals(mesh)

    axis_u = up_axis.upper()
    if axis_u == "Y":
        rot = trimesh.transformations.rotation_matrix(np.pi / 2.0, [1.0, 0.0, 0.0])
        mesh.apply_transform(rot)
    elif axis_u != "Z":
        raise CadKitError(f"up_axis must be 'Z' or 'Y', got {up_axis!r}.")

    scale_f = _ensure_positive_float(scale, "scale")
    if scale_f != 1.0:
        mesh.apply_scale(scale_f)

    if target_height_mm is not None:
        target_h = _ensure_positive_float(target_height_mm, "target_height_mm")
        dz = float(mesh.bounds[1][2] - mesh.bounds[0][2])
        if dz <= 1e-6:
            raise CadKitError("Cannot scale mesh to target_height_mm because Z height is ~0.")
        mesh.apply_scale(target_h / dz)

    if ground:
        bmin, bmax = mesh.bounds
        cx = 0.5 * (float(bmin[0]) + float(bmax[0]))
        cy = 0.5 * (float(bmin[1]) + float(bmax[1]))
        mesh.apply_translation([-cx, -cy, -float(bmin[2])])

    return CadPart(name=name, _mesh=mesh)


def mesh_boolean(
    a: CadPart,
    b: CadPart | Sequence[CadPart],
    *,
    op: Literal["union", "difference", "intersection"] = "union",
    name: str | None = None,
) -> CadPart:
    """Perform a watertight manifold3d boolean operation across CadParts."""
    others = list(b) if isinstance(b, Sequence) and not isinstance(b, (str, bytes)) else [b]
    if not others:
        raise CadKitError("mesh_boolean requires at least one right-hand operand.")

    meshes = [a.to_trimesh(), *(item.to_trimesh() for item in others)]
    for idx, mesh in enumerate(meshes):
        if not mesh.is_volume:
            raise CadKitError(
                f"Operand #{idx} in mesh_boolean ({op}) is not a valid closed volume."
            )

    try:
        if op == "union":
            out = trimesh.boolean.union(meshes, engine="manifold", check_volume=True)
        elif op == "difference":
            out = trimesh.boolean.difference(meshes, engine="manifold", check_volume=True)
        elif op == "intersection":
            out = trimesh.boolean.intersection(meshes, engine="manifold", check_volume=True)
        else:
            raise CadKitError(f"Unsupported mesh_boolean op {op!r}.")
    except CadKitError:
        raise
    except Exception as exc:
        raise CadKitError(f"manifold3d boolean '{op}' failed: {exc}") from exc

    if not isinstance(out, trimesh.Trimesh) or out.is_empty:
        raise CadKitError(f"manifold3d boolean '{op}' produced an empty mesh.")

    return CadPart(name=name or a.name, _mesh=out)
